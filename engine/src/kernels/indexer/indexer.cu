// indexer.cu — GLM-5.3-Flash DSA indexer kernels (contract and numerics: indexer.h).
// Starting point: HY4's IndexPool in its final form (base + P2114 sampled bound, P2117 lean epilogue, P2118 row tiles)
// generalised by the shape constants; GLM's pooling (softmax(gate + ape) of LayerNorm'ed keys), query rotation and
// head-weight scaling follow upstream's Triton kernels (nvidia/ops/kpool_compress.py) operation by operation. The score
// kernels (k_score, P2108 / P2112 / P2122) and the head-weight GEMV are the common kernels/idxsel/score.cuh's, shared
// with GLM-5.3 (the same code, the pool pages as idxsel::Keys).
#include "kernels/indexer/indexer.h"

#include <algorithm>
#include <climits>

#include "core/log.h"
#include "kernels/idxsel/idxsel.cuh"  // the selection (dense path, P2109 / P2112 / P2113 selects, P2111 merge, merge)
#include "kernels/idxsel/score.cuh"   // the score kernels (base, P2108, P2112 / P2122) and the head weights
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace glm53f {
static_assert(kIdxHeads == idxsel::kKeyHeads && kIdxDim == idxsel::kKeyDim && kIdxKeyBytes == idxsel::kKeyBytes &&
                  kIdxPagePools == idxsel::kBlkEnt && kIdxPage == idxsel::kKeyBlock,
              "the pool pages the score kernels read (kernels/idxsel/score.cuh)");
namespace {

constexpr unsigned kFull = 0xffffffffu;
constexpr float kHad = 0.08838834764831845f;  // 128^-½ (Triton's constant, as fp32)
constexpr float kLog2e = 1.4426950408889634f;  // Triton's exp lowering: ex2.approx(x · 0x3FB8AA3B)
constexpr float kWNorm = 0.015625f;             // (128 · 32)^-½, exact
constexpr float kInv448 = float(1.0 / 448.0);    // upstream's fp8_max_inv

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
// Triton's fp32 `/`
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// Triton's fp32 tl.exp: ex2.approx.f32 of x · log2e (one fp32 multiply first)
__device__ __forceinline__ float tl_exp(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(x, kLog2e)));
  return r;
}
using idxsel::find_seq;  // the selection's order key (okey: −0 ranks with +0), key64 = okey << 32 | ~g, row → sequence
using idxsel::key64;
using idxsel::okey;

template <bool PDL>
__device__ __forceinline__ void pdl_enter() {
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
}

// pools this rank scores for a row at position p: none when the row's complete pools U = (p+1)/4 fit the top 512
// (every token is selected: idx_merge writes them without scores)
__host__ __device__ inline int row_local(int p, int rank, int nrank) { return idxsel::row_local<IdxRule>(p, rank, nrank); }

// ---- RFQ on one warp: lane l holds dims 4l … 4l+3 --------------------------------------------------------------------
// natural-order FWHT, strides 1, 2 in the lane, 4 … 64 over lanes (xor 1 … 16): lower a + b, upper a − b
__device__ __forceinline__ void fwht128(float (&v)[4], int l) {
  float a = v[0], b = v[1];
  v[0] = __fadd_rn(a, b), v[1] = __fsub_rn(a, b);
  a = v[2], b = v[3];
  v[2] = __fadd_rn(a, b), v[3] = __fsub_rn(a, b);
  a = v[0], b = v[2];
  v[0] = __fadd_rn(a, b), v[2] = __fsub_rn(a, b);
  a = v[1], b = v[3];
  v[1] = __fadd_rn(a, b), v[3] = __fsub_rn(a, b);
#pragma unroll
  for (int st = 1; st < 32; st <<= 1)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float o = __shfl_xor_sync(kFull, v[j], st);
      v[j] = (l & st) ? __fsub_rn(o, v[j]) : __fadd_rn(v[j], o);
    }
}
// y = bf16(H128(x) · 128^-½) → e4m3 bytes at their MMA-order places of out[128] (via the warp's 128 B of smem),
// returns s = 2^ceil(log2(max(amax, 1e-4) · fp32(1/448)))
__device__ __forceinline__ float rfq(float (&v)[4], uint8_t* out, uint8_t* stage, int l) {
  fwht128(v, l);
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = bfr(__fmul_rn(v[j], kHad));
    am = fmaxf(am, fabsf(v[j]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, o));
  const float scale = exp2f(ceilf(log2f(__fmul_rn(fmaxf(am, 1e-4f), kInv448))));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float q = fminf(fmaxf(div_full(v[j], scale), -448.f), 448.f);
    stage[idx_pos_of(4 * l + j)] = uint8_t(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
  }
  __syncwarp();
  reinterpret_cast<uint32_t*>(out)[l] = reinterpret_cast<const uint32_t*>(stage)[l];
  __syncwarp();
  return scale;
}

// ---- query: warp per (row, head), 4 a block ----------------------------------------------------------------------------
template <bool PDL = false>
__global__ void __launch_bounds__(128) k_query(const bf16* __restrict__ q, const float* __restrict__ w, int M,
                                               uint8_t* __restrict__ q8, float* __restrict__ wq) {
  pdl_enter<PDL>();
  __shared__ __align__(16) uint8_t stage[4][128];
  const int wi = threadIdx.x >> 5, u = blockIdx.x * 4 + wi, l = threadIdx.x & 31;
  if (u >= M * kIdxHeads) return;
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(q + (size_t)u * kIdxDim) + l);
  const bf16* e = reinterpret_cast<const bf16*>(&raw);
  float v[4] = {bf(e[0]), bf(e[1]), bf(e[2]), bf(e[3])};
  const float scale = rfq(v, q8 + (size_t)u * kIdxDim, stage[wi], l);
  if (l == 0) wq[u] = __fmul_rn(__fmul_rn(w[u], scale), kWNorm);
}

// ---- pooling -------------------------------------------------------------------------------------------------------
// LayerNorm of one row on a warp (lane: dims 4l … 4l+3), fixed order: Σx in the lane, xor 16 … 1; mean = Σ · 1/128;
// Σ(x − mean)² likewise (FMA chain in the lane); rstd = rsqrt(var + 1e-6); y = bf16(fma((x − mean) · rstd, w, b))
__device__ __forceinline__ void layer_norm(float (&v)[4], const bf16* __restrict__ lw, const bf16* __restrict__ lb,
                                           int l) {
  float s = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), v[2]), v[3]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(kFull, s, o));
  const float mean = __fmul_rn(s, 0.0078125f);
  float d[4];
#pragma unroll
  for (int j = 0; j < 4; j++) d[j] = __fsub_rn(v[j], mean);
  float ss = __fmul_rn(d[0], d[0]);
#pragma unroll
  for (int j = 1; j < 4; j++) ss = __fmaf_rn(d[j], d[j], ss);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(kFull, ss, o));
  const float rstd = rsqrtf(__fadd_rn(__fmul_rn(ss, 0.0078125f), 1e-6f));
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = bfr(__fmaf_rn(__fmul_rn(d[j], rstd), bf(lw[4 * l + j]), bf(lb[4 * l + j])));
}
__device__ __forceinline__ void ld4(const bf16* p, float (&v)[4], int l) {
  const uint2 raw = *(reinterpret_cast<const uint2*>(p) + l);
  const bf16* e = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = bf(e[j]);
}
__device__ __forceinline__ void st4(bf16* p, const float (&v)[4], int l) {
  uint2 raw;
  bf16* e = reinterpret_cast<bf16*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; j++) e[j] = __float2bfloat16_rn(v[j]);
  *(reinterpret_cast<uint2*>(p) + l) = raw;
}

// one warp per pool slot (pools completed in the step, all sequences); idle when the pool is the other rank's.
// Members: this step's rows (kn by LayerNorm here) or the ring (earlier steps). kpool_compress.
// _kpool_softmax_rotate_write_cache_kernel / _kpool_decode_update_batched_kernel per channel: a_s = gate_s + ape_s,
// max, ex2 weights, den sum, num fma chain, div.full.
template <bool PDL = false>
__global__ void __launch_bounds__(128) k_pool(const bf16* __restrict__ kraw, const bf16* __restrict__ gate,
                                              const IdxSeq* __restrict__ seqs, int B, int nslot, IdxW w, IdxCache c) {
  pdl_enter<PDL>();
  __shared__ __align__(16) uint8_t stage[4][128];
  const int wi = threadIdx.x >> 5, l = threadIdx.x & 31, slot = blockIdx.x * 4 + wi;
  int si = -1, g = 0, cum = 0;
  for (int i = 0; i < B && slot < nslot; i++) {
    const IdxSeq q = seqs[i];
    const int cnt = (q.pos0 + q.n) / kIdxPool - q.pos0 / kIdxPool;
    if (slot < cum + cnt) {
      si = i, g = q.pos0 / kIdxPool + slot - cum;
      break;
    }
    cum += cnt;
  }
  if (si < 0 || idx_owner(g, c.nrank) != c.rank) return;  // warp-uniform
  const IdxSeq q = seqs[si];
  float kv[kIdxPool][4], gv[kIdxPool][4];
#pragma unroll
  for (int s = 0; s < kIdxPool; s++) {
    const int m = kIdxPool * g + s;
    if (m >= q.pos0) {
      const size_t row = size_t(q.row0 + m - q.pos0);
      ld4(kraw + row * kIdxDim, kv[s], l);
      layer_norm(kv[s], w.ln_w, w.ln_b, l);
      ld4(gate + row * kIdxDim, gv[s], l);
    } else {
      const bf16* rg = c.ring + ((size_t)q.slot * kIdxRing + m % kIdxRing) * 2 * kIdxDim;
      ld4(rg, kv[s], l);
      ld4(rg + kIdxDim, gv[s], l);
    }
  }
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float a[kIdxPool], mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < kIdxPool; s++) {
      a[s] = __fadd_rn(gv[s][j], bf(w.ape[s * kIdxDim + 4 * l + j]));
      mx = fmaxf(mx, a[s]);
    }
    float num = 0.f, den = 0.f;
#pragma unroll
    for (int s = 0; s < kIdxPool; s++) {
      const float e = tl_exp(__fsub_rn(a[s], mx));
      num = __fmaf_rn(kv[s][j], e, num);
      den = __fadd_rn(den, e);
    }
    v[j] = bfr(div_full(num, den));  // den ≥ 1 (the max member's weight is 1)
  }
  const int lg = idx_local(g, c.nrank);
  uint8_t* page = c.pool + ((size_t)q.slot * c.slot_pages + (lg >> 6)) * kIdxPage;
  const float scale = rfq(v, page + (lg & 63) * kIdxKeyBytes, stage[wi], l);
  if (l == 0) reinterpret_cast<float*>(page + kIdxPagePools * kIdxKeyBytes)[lg & 63] = scale;
}

// the step's last ≤ 16 rows of each sequence → ring[slot][pos % 16] = (kn, gate); after k_pool read the members.
// grid (B, 16 / 4): warp per position
template <bool PDL = false>
__global__ void __launch_bounds__(128) k_ring(const bf16* __restrict__ kraw, const bf16* __restrict__ gate,
                                              const IdxSeq* __restrict__ seqs, IdxW w, IdxCache c) {
  pdl_enter<PDL>();
  const IdxSeq q = seqs[blockIdx.x];
  const int l = threadIdx.x & 31, k = blockIdx.y * 4 + (threadIdx.x >> 5);
  const int lo = max(q.pos0, q.pos0 + q.n - kIdxRing), pos = lo + k;
  if (pos >= q.pos0 + q.n) return;
  const size_t row = size_t(q.row0 + pos - q.pos0);
  bf16* rg = c.ring + ((size_t)q.slot * kIdxRing + pos % kIdxRing) * 2 * kIdxDim;
  float v[4];
  ld4(kraw + row * kIdxDim, v, l);
  layer_norm(v, w.ln_w, w.ln_b, l);
  st4(rg, v, l);
  ld4(gate + row * kIdxDim, v, l);
  st4(rg + kIdxDim, v, l);
}

// ---- scores: kernels/idxsel/score.cuh (k_score, P2108 k_sq, P2112 / P2122 k_sqb) with IdxRule ------------------------
using idxsel::kCG;       // pools a base score CTA (the dense path's score row stride is a multiple of it)
using idxsel::ns_count;  // the sampled bound's index maps (sample, P2110's pools outside it)
using idxsel::sample_count;

// ---- selection: kernels/idxsel (the dense path's k_sel0 + merge tree, the sampled path's k_t0 / k_csel, P2109 / P2112
// k_dsel, P2113 k_t0s / k_csels, P2111 k_merge2, the final merge) with IdxRule ----------------------------------------------

// tests: the LayerNorm of k_pool / k_ring, warp per row
__global__ void __launch_bounds__(128) k_knorm(const bf16* __restrict__ kraw, int M, IdxW w, bf16* __restrict__ kn) {
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (r >= M) return;
  float v[4];
  ld4(kraw + (size_t)r * kIdxDim, v, l);
  layer_norm(v, w.ln_w, w.ln_b, l);
  st4(kn + (size_t)r * kIdxDim, v, l);
}

int round_up(int a, int b) { return (a + b - 1) / b * b; }

int g_path = -1, g_stride = 0;  // tests (idx_force_path)
int g_cap = 0;                  // tests (idx_dsel_cap)

// sample page stride (HY4 P2114, measured there at 128K … 512K, 4096 rows): the least pow2 ≥ 4 with a sample of
// ≤ 132 pages, ≥ 16 above 34K local pools
int stride_for(int nmax) { return g_stride ? g_stride : idxsel::sample_stride(nmax); }
constexpr int kMinN = 12288;  // the sampled path from this many local pools (prefill kind, M > 64)

// a pass's workspace layout (kernels/idxsel/score.cuh plan_of): the path by this model's gates, its sample stride
using Plan = idxsel::Plan;
Plan plan(int M, int max_pos, int rank, int nrank, bool prefill) {
  const int nmax = std::max(1, row_local(max_pos, rank, nrank));
  const bool sampled = g_path >= 0 ? g_path == 1 : (prefill && M > 64 && nmax >= kMinN);
  return idxsel::plan_of<IdxRule>(nmax, sampled, sampled ? stride_for(nmax) : 0);
}

// launches: the PDL instance (P380 dec_pdl, M ≤ 64) or the plain one — the same kernel body
template <typename... P, typename... A>
void go(bool pdl, void (*kb)(P...), void (*kp)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A... args) {
  if (pdl) p380::launch(kp, g, b, smem, s, args...);
  else kb<<<g, b, smem, s>>>(static_cast<P>(args)...);
}

bool al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }
// the score kernels' view of this rank's pool pages (64 pools a page = idxsel's 64-entry key blocks)
idxsel::Keys keys_of(const IdxCache& c) { return idxsel::Keys{c.pool, c.slot_pages, c.rank, c.nrank}; }
// P2108's tiles stage up to 16 rows (66 KiB): the dynamic shared memory limit raised once
void sq_init() { idxsel::sq_init<IdxRule>(); }
// P2112: one decode-kind score pass (okeys) counting the rows' prefixes into gh (P2122 idx_hist_cpa: the form without
// bulk copies, same bits)
void score_hist(int imax, bool pdl, cudaStream_t s, const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B,
                int r0, int rows, IdxCache c, uint32_t* Lk, int ldl, int* gh) {
  idxsel::score_hist<IdxRule>(imax, pdl, s, q8, wq, seqs, B, r0, rows, keys_of(c), Lk, ldl, gh,
                              patch::on(patch::idx_hist_cpa));
}
// one score pass over local (or sample / outside-sample) indices [0, imax): the base k_score, or (sq: decode-kind
// steps at long context) P2108's k_sq
template <int kMode, bool kSkip = false>
void score(int imax, bool sq, bool pdl, cudaStream_t s, const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B,
           int r0, int rows, IdxCache c, int st, float* L, uint32_t* Lk, int ldl, const uint64_t* T0, int* cnt,
           uint32_t* ck, int* cg, long cand_ld) {
  idxsel::score<IdxRule, kMode, kSkip>(imax, sq, pdl, s, q8, wq, seqs, B, r0, rows, keys_of(c), st, L, Lk, ldl, T0, cnt,
                                       ck, cg, cand_ld);
}

// P2108 / P2109 from this many local pools (decode kind; ~96K context): measured 11-30 better at 128K and 1M, slower
// at 8K (latency-bound there: staging + the row selection's fixed steps); P2111 above this many rows (prefill)
int g_min_pools = -1, g_min_rows = -1;  // tests (idx_test_gates)
int min_pools() { return g_min_pools >= 0 ? g_min_pools : kMinN; }
int min_rows() { return g_min_rows >= 0 ? g_min_rows : 64; }

}  // namespace

// ---- host --------------------------------------------------------------------------------------------------------------
void idx_weights(const bf16* x, int M, const IdxW& w, float* out, cudaStream_t s) {
  if (M <= 0) return;  // kernels/idxsel/score.cuh's GEMV, 32 K segments, w as summed
  idxsel::head_weights<kIdxHid, kIdxHeads>(x, M, w.wp, idxsel::HwPlain{}, out, p380::on(M), s);
}

void idx_query(const bf16* q, const float* w, int M, uint8_t* q8, float* wq, cudaStream_t s) {
  if (M <= 0) return;
  go(p380::on(M), k_query<false>, k_query<true>, dim3(cdiv(M * kIdxHeads, 4)), dim3(128), 0, s, q, w, M, q8, wq);
}

void idx_kpool(const bf16* kraw, const bf16* gate, const IdxSeq* seqs, int B, int M, const IdxW& w, IdxCache c,
               cudaStream_t s) {
  if (B <= 0 || M <= 0) return;
  const bool pdl = p380::on(M);
  const int nslot = (M + 3 * B) / kIdxPool;
  if (nslot > 0)
    go(pdl, k_pool<false>, k_pool<true>, dim3(cdiv(nslot, 4)), dim3(128), 0, s, kraw, gate, seqs, B, nslot, w, c);
  go(pdl, k_ring<false>, k_ring<true>, dim3(B, kIdxRing / 4), dim3(128), 0, s, kraw, gate, seqs, w, c);
}

int idx_score_ld(int max_pos, int rank, int nrank) {
  return round_up(std::max(1, row_local(max_pos, rank, nrank)), kCG);
}

void idx_score(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
               IdxCache c, float* L, int ldl, cudaStream_t s) {
  const int ul = row_local(max_pos, c.rank, c.nrank);
  if (rows <= 0 || ul <= 0) return;
  const bool sq = patch::on(patch::idx_score_sq) && al16(q8) && al16(wq);  // tests: P2108's kernel at any length
  if (sq) sq_init();
  score<0>(ul, sq, false, s, q8, wq, seqs, B, r0, rows, c, 1, L, nullptr, ldl, nullptr, nullptr, nullptr, nullptr, 0);
}

size_t idx_ws_bytes(int rows, int max_pos, int nrank, bool prefill) {
  size_t m = 0;  // the base's layouts; P2109's decode keys (+ P2112's 8 KiB of counts) a row fit the dense one from
  for (int r = 0; r < nrank; r++) {  // 12288 local pools on — below (tests' opened gates) the larger of the two
    const Plan p = plan(rows, max_pos, r, nrank, prefill);
    m = std::max({m, p.per_row, size_t(round_up(p.nmax, 4)) * 4 + 8192});
  }
  return m * size_t(std::max(rows, 1));
}

void idx_select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, bool prefill,
                IdxCache c, IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s) {
  if (M <= 0) return;
  const bool pdl = p380::on(M);
  const int nmax = std::max(1, row_local(max_pos, c.rank, c.nrank));
  const bool sq = !prefill && nmax >= min_pools() && patch::on(patch::idx_score_sq) && al16(q8) && al16(wq);
  if (sq) sq_init();
  char* w = static_cast<char*>(ws);
  if (sq && patch::on(patch::idx_dec_sel)) {  // P2109: okeys at the local index, then a CTA a row
    const bool hist = patch::on(patch::idx_dec_hist);  // P2112
    const int ldk = round_up(nmax, 4);
    const size_t per_row = size_t(ldk) * 4 + (hist ? size_t(idxsel::p645::kBins) * 4 : 0);
    const int P = int(std::min<size_t>(M, ws_bytes / per_row));
    if (P < 1) qlog::fail("indexer", "workspace %zu B < one row (%zu B)", ws_bytes, per_row);
    uint32_t* Lk = reinterpret_cast<uint32_t*>(w);
    int* gh = reinterpret_cast<int*>(w + size_t(P) * ldk * 4);  // P2112: [P][2048] counts
    const int cap = g_cap > 0 ? std::min(g_cap, idxsel::kDselCap) : idxsel::kDselCap;
    for (int r0 = 0; r0 < M; r0 += P) {
      const int rows = std::min(P, M - r0);
      IdxCand* o = cand + (size_t)r0 * kIdxList;
      if (hist) {
        go(pdl, idxsel::p645::k_hzero<false>, idxsel::p645::k_hzero<true>, dim3(rows), dim3(256), 0, s, gh);
        score_hist(nmax, pdl, s, q8, wq, seqs, B, r0, rows, c, Lk, ldk, gh);
        go(pdl, idxsel::k_dsel<IdxRule, false, true>, idxsel::k_dsel<IdxRule, true, true>, dim3(rows),
           dim3(idxsel::kDselThreads), 0, s, Lk, ldk, seqs, B, r0, c.rank, c.nrank, o, cap, (const int*)gh);
        continue;
      }
      score<1>(nmax, true, pdl, s, q8, wq, seqs, B, r0, rows, c, 1, nullptr, Lk, ldk, nullptr, nullptr, nullptr,
               nullptr, 0);
      go(pdl, idxsel::k_dsel<IdxRule, false>, idxsel::k_dsel<IdxRule, true>, dim3(rows), dim3(idxsel::kDselThreads), 0,
         s, Lk, ldk, seqs, B, r0, c.rank, c.nrank, o, cap, (const int*)nullptr);
    }
    return;
  }
  const Plan p = plan(M, max_pos, c.rank, c.nrank, prefill);
  const int P = int(std::min<size_t>(M, ws_bytes / p.per_row));
  if (P < 1) qlog::fail("indexer", "workspace %zu B < one row (%zu B)", ws_bytes, p.per_row);
  if (p.sampled) {
    const bool app = patch::on(patch::idx_sample_once) && p.st > 1;  // P2110
    const bool pfsel = patch::on(patch::idx_pf_hist);                 // P2113
    uint64_t* T0 = reinterpret_cast<uint64_t*>(w);
    int* cnt = reinterpret_cast<int*>(w + size_t(P) * 8);
    uint32_t* ck = reinterpret_cast<uint32_t*>(w + size_t(P) * 16);
    int* cg = reinterpret_cast<int*>(ck + size_t(P) * p.ldc);
    uint32_t* Lk = reinterpret_cast<uint32_t*>(cg + size_t(P) * p.ldc);
    const int ns = sample_count(p.nmax, p.st);
    for (int r0 = 0; r0 < M; r0 += P) {
      const int rows = std::min(P, M - r0);
      score<1>(ns, false, pdl, s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, Lk, p.ldk, nullptr, nullptr, nullptr,
               nullptr, 0);
      if (pfsel)  // P2113
        idxsel::k_t0s<IdxRule><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, p.ldk, seqs, B, r0, c.rank, c.nrank, p.st, T0,
                                                                    cnt, ck, cg, p.ldc, app ? 1 : 0);
      else
        idxsel::k_t0<IdxRule><<<rows, 256, 0, s>>>(Lk, p.ldk, seqs, B, r0, c.rank, c.nrank, p.st, T0, cnt, ck, cg,
                                                    p.ldc, app ? 1 : 0);
      if (app)
        score<2, true>(ns_count(p.nmax, p.st), false, pdl, s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0,
                       T0, cnt, ck, cg, p.ldc);
      else
        score<2>(p.nmax, false, pdl, s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
                 p.ldc);
      if (pfsel)
        idxsel::k_csels<IdxRule><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c.rank, c.nrank,
                                                                      cand + (size_t)r0 * kIdxList);
      else
        idxsel::k_csel<IdxRule><<<rows, 256, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c.rank, c.nrank,
                                                      cand + (size_t)r0 * kIdxList);
    }
    return;
  }
  float* L = reinterpret_cast<float*>(w);
  IdxCand* la = reinterpret_cast<IdxCand*>(w + size_t(P) * p.ldl * 4);
  IdxCand* lb = la + size_t(P) * p.nch * kIdxList;
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    score<0>(p.nmax, sq, pdl, s, q8, wq, seqs, B, r0, rows, c, 1, L, nullptr, p.ldl, nullptr, nullptr, nullptr, nullptr,
             0);
    idxsel::select_dense<IdxRule>(L, p.ldl, seqs, B, r0, rows, c.rank, c.nrank, p.nch, la, lb,
                                  cand + (size_t)r0 * kIdxList, pdl, s);
  }
}

void idx_merge(const IdxCand* cand, int nrank, const IdxSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s) {
  if (M <= 0) return;
  if (nrank <= 2 && M > min_rows() && patch::on(patch::idx_merge2)) {  // P2111
    idxsel::k_merge2<IdxRule><<<M, idxsel::kM2Threads, 0, s>>>(cand, long(M) * kIdxList, nrank, seqs, B, idx, cnt);
    return;
  }
  idxsel::merge_final<IdxRule>(cand, nrank, seqs, B, M, idx, cnt, p380::on(M), s);
}

void idx_force_path(int path, int stride) { g_path = path, g_stride = stride; }
void idx_dsel_cap(int cap) { g_cap = cap; }
void idx_test_gates(int min_pools, int min_rows) { g_min_pools = min_pools, g_min_rows = min_rows; }

void idx_knorm(const bf16* kraw, int M, const IdxW& w, bf16* kn, cudaStream_t s) {
  if (M > 0) k_knorm<<<cdiv(M, 4), 128, 0, s>>>(kraw, M, w, kn);
}

}  // namespace glm53f
