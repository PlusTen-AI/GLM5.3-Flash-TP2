// indexer.cu — GLM-5.3-Flash DSA indexer kernels (contract and numerics: indexer.h).
// Starting point: HY4's IndexPool in its final form (base + P330 sampled bound, P421 lean epilogue, P562 row tiles)
// generalised by the shape constants; GLM's pooling (softmax(gate + ape) of LayerNorm'ed keys), query rotation and
// head-weight scaling follow upstream's Triton kernels (nvidia/ops/kpool_compress.py) operation by operation.
#include "kernels/indexer/indexer.h"

#include <algorithm>
#include <climits>

#include "core/log.h"

namespace glm53f {
namespace {

constexpr unsigned kFull = 0xffffffffu;
constexpr float kHad = 0.08838834764831845f;  // 128^-½ (Triton's constant, as fp32)
constexpr float kLog2e = 1.4426950408889634f;  // Triton's exp lowering: ex2.approx(x · 0x3FB8AA3B)
constexpr float kWNorm = 0.015625f;             // (128 · 32)^-½, exact
constexpr float kInv448 = float(1.0 / 448.0);    // upstream's fp8_max_inv
constexpr int kHalves = kIdxHeads / 16;         // 16-head halves a row (2)
constexpr int kNSeg = kIdxHid / 128;            // head-weight K segments (32)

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
__device__ __forceinline__ uint32_t okey(float f) {
  if (f == 0.f) f = 0.f;  // −0 ranks with +0
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ uint64_t key64(uint32_t k, int g) { return (uint64_t(k) << 32) | uint32_t(~uint32_t(g)); }

template <bool PDL>
__device__ __forceinline__ void pdl_enter() {
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
}

__device__ __forceinline__ int find_seq(const IdxSeq* s, int B, int r) {
  for (int i = 0; i < B; i++)
    if (r >= s[i].row0 && r < s[i].row0 + s[i].n) return i;
  return -1;
}
// pools this rank scores for a row at position p: none when the row's complete pools U = (p+1)/4 fit the top 512
// (every token is selected: idx_merge writes them without scores)
__host__ __device__ inline int row_local(int p, int rank, int nrank) {
  const int U = (p + 1) / kIdxPool;
  return U > kIdxTop ? idx_local_count(U, rank, nrank) : 0;
}

// D += A · B, m16n8k32 e4m3 × e4m3 → fp32
__device__ __forceinline__ void mma_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// b12x's instruction: block-scaled MXFP8 with unit scales (probe only)
__device__ __forceinline__ void mma_mx_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
  const uint32_t sf = 0x7F7F7F7Fu;
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sf), "h"(z), "h"(z), "r"(sf), "h"(z), "h"(z));
}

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

// ---- head weights ----------------------------------------------------------------------------------------------------
// block = 16·RT rows × HB heads (thread = RT rows × 1 head); per output 32 FMA chains of 128 k from 0, added in order
template <int RT, int HB, bool PDL = false>
__global__ void __launch_bounds__(16 * HB) k_hw(const bf16* __restrict__ x, int M, const bf16* __restrict__ wp,
                                                float* __restrict__ out) {
  pdl_enter<PDL>();
  constexpr int R = 16 * RT, NT = 16 * HB;
  __shared__ float xs[R][129];
  __shared__ float ws[HB][129];
  const int r0 = blockIdx.x * R, h0 = blockIdx.y * HB, tid = threadIdx.x;
  const int th = tid % HB, tr = tid / HB;  // rows tr + 16·i? no: rows RT·tr … RT·tr + RT − 1
  float tot[RT];
#pragma unroll
  for (int i = 0; i < RT; i++) tot[i] = 0.f;
  for (int s = 0; s < kNSeg; s++) {
    for (int i = tid; i < R * 16; i += NT) {
      const int r = i >> 4, q = i & 15;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r0 + r < M) v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * kIdxHid + 128 * s) + q);
      const bf16* e = reinterpret_cast<const bf16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; j++) xs[r][8 * q + j] = bf(e[j]);
    }
    for (int i = tid; i < HB * 16; i += NT) {
      const int h = i >> 4, q = i & 15;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(wp + (size_t)(h0 + h) * kIdxHid + 128 * s) + q);
      const bf16* e = reinterpret_cast<const bf16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; j++) ws[h][8 * q + j] = bf(e[j]);
    }
    __syncthreads();
    float p[RT];
#pragma unroll
    for (int i = 0; i < RT; i++) p[i] = 0.f;
#pragma unroll 8
    for (int k = 0; k < 128; k++) {
      const float wv = ws[th][k];
#pragma unroll
      for (int i = 0; i < RT; i++) p[i] = __fmaf_rn(xs[RT * tr + i][k], wv, p[i]);
    }
#pragma unroll
    for (int i = 0; i < RT; i++) tot[i] = __fadd_rn(tot[i], p[i]);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < RT; i++)
    if (r0 + RT * tr + i < M) out[(size_t)(r0 + RT * tr + i) * kIdxHeads + h0 + th] = tot[i];
}

// decode / mid (M ≤ 64): block = one head × ≤ 4 rows, thread = one K segment (its 128 weights in registers, loaded
// first); the 32 segment chains to smem, folded in order by one thread a row — k_hw's chains and sums: same bits
constexpr int kHwRows = 4;
template <bool PDL = false>
__global__ void __launch_bounds__(32) k_hw_dec(const bf16* __restrict__ x, int M, const bf16* __restrict__ wp,
                                               float* __restrict__ out) {
  __shared__ float part[kNSeg][kHwRows];
  const int s = threadIdx.x, h = blockIdx.x, r0 = blockIdx.y * kHwRows, nr = min(kHwRows, M - r0);
  uint4 wr[16];
  const uint4* wsrc = reinterpret_cast<const uint4*>(wp + (size_t)h * kIdxHid + 128 * s);
#pragma unroll
  for (int q = 0; q < 16; q++) wr[q] = __ldg(wsrc + q);
  pdl_enter<PDL>();
#pragma unroll
  for (int r = 0; r < kHwRows; r++) {
    if (r < nr) {
      const uint4* xs = reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * kIdxHid + 128 * s);
      uint4 xv[16];
#pragma unroll
      for (int q = 0; q < 16; q++) xv[q] = __ldg(xs + q);
      float p = 0.f;
#pragma unroll
      for (int q = 0; q < 16; q++) {
        const bf16* xe = reinterpret_cast<const bf16*>(&xv[q]);
        const bf16* we = reinterpret_cast<const bf16*>(&wr[q]);
#pragma unroll
        for (int j = 0; j < 8; j++) p = __fmaf_rn(bf(xe[j]), bf(we[j]), p);
      }
      part[s][r] = p;
    }
  }
  __syncthreads();
  if (s < nr) {
    float t = 0.f;
#pragma unroll 8
    for (int j = 0; j < kNSeg; j++) t = __fadd_rn(t, part[j][s]);
    out[(size_t)(r0 + s) * kIdxHeads + h] = t;
  }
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

// ---- scores ----------------------------------------------------------------------------------------------------------
constexpr int kCG = 256;  // pools a CTA: 8 warps × 2 tiles of 16
constexpr int kCR = 64;   // rows a CTA (one sequence)

__host__ __device__ inline int sample_count(int ul, int st) {  // sampled pools below local count ul
  const int fp = ul >> 6, rem = ul & 63;
  return 64 * ((fp + st - 1) / st) + (fp % st == 0 ? rem : 0);
}
__device__ __forceinline__ int sample_lg(int j, int st) { return ((j >> 6) * st) << 6 | (j & 63); }

// kMode 0: fp32 scores at local index; 1: okeys at sample index (pools of local pages ≡ 0 mod st); 2: (okey, g) with
// key64 ≥ T0[row] appended to the row's candidates. Block = 256 pools (warp w: tiles of 16 at 32w, 32w + 16, keys as
// the MMA A operand in registers) × ≤ 64 rows of one sequence; per row two 16-head halves (B = the query heads),
// the next half's 16 MMAs issued before this half's epilogue. Per lane at the end: its own pool G (tile hi = t4 >> 1,
// group g + 8·(t4 & 1)) — the transposed head sum (HY4 P421): 3 shuffles a half.
template <int kMode, bool PDL = false>
__global__ void __launch_bounds__(256, 2) k_score(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                  const IdxSeq* __restrict__ seqs, int B, int r0, int nrows,
                                                  IdxCache c, int st, float* __restrict__ L,
                                                  uint32_t* __restrict__ Lk, int ldl, const uint64_t* __restrict__ T0,
                                                  int* __restrict__ cnt, uint32_t* __restrict__ ck,
                                                  int* __restrict__ cg, long cand_ld) {
  pdl_enter<PDL>();
  __shared__ int sul[kCR];
  int t = blockIdx.y, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kCR - 1) / kCR : 0;
    if (t < nt) {
      si = i, tr0 = a + kCR * t, tn = min(kCR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;
  const IdxSeq q = seqs[si];
  const int ulmax = row_local(q.pos0 + tr0 + tn - 1 - q.row0, c.rank, c.nrank);
  const int imax = kMode == 1 ? sample_count(ulmax, st) : ulmax;
  if (blockIdx.x * kCG >= imax) return;
  if (threadIdx.x < tn) {
    const int ul = row_local(q.pos0 + tr0 + int(threadIdx.x) - q.row0, c.rank, c.nrank);
    sul[threadIdx.x] = kMode == 1 ? sample_count(ul, st) : ul;
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int odd = t4 & 1, hi = t4 >> 1;
  const int i0 = blockIdx.x * kCG + 32 * w;
  if (i0 >= imax) return;
  const uint8_t* base = c.pool + (size_t)q.slot * c.slot_pages * kIdxPage;
  uint32_t ka[2][8], kb[2][8];
  float sown = 0.f;
  int gown = 0;
  const int iown = i0 + 16 * hi + g + 8 * odd;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int ia = i0 + 16 * u + g, ib = ia + 8;
    const int la = kMode == 1 ? sample_lg(ia, st) : ia, lb = kMode == 1 ? sample_lg(ib, st) : ib;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
    float sa = 0.f, sb = 0.f;
    if (ia < imax) {
      const uint8_t* pg = base + (size_t)(la >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * kIdxKeyBytes + 32 * t4);
      v0 = __ldg(p), v1 = __ldg(p + 1);
      sa = reinterpret_cast<const float*>(pg + kIdxPagePools * kIdxKeyBytes)[la & 63];
    }
    if (ib < imax) {
      const uint8_t* pg = base + (size_t)(lb >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * kIdxKeyBytes + 32 * t4);
      v2 = __ldg(p), v3 = __ldg(p + 1);
      sb = reinterpret_cast<const float*>(pg + kIdxPagePools * kIdxKeyBytes)[lb & 63];
    }
    ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
    ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
    kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
    kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
    if (u == hi) {
      sown = odd ? sb : sa;
      gown = idx_global(odd ? lb : la, c.rank, c.nrank);
    }
  }
  int rs = 0;  // rows ascend in bound: skip those that see none of the warp's pools
  while (rs < tn && sul[rs] <= i0) rs++;
  if (rs >= tn) return;

  // half j of row rr: B fragments of heads 16j + g (n-tile 0) and 16j + 8 + g (n-tile 1); weights of the lane's heads
  auto ldx = [&](int rr, int j, uint4 (&x)[4]) {
    const int r = tr0 + rr;
    const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + 16 * j + g) * kIdxDim + 32 * t4);
    const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + 16 * j + 8 + g) * kIdxDim + 32 * t4);
    x[0] = __ldg(qa), x[1] = __ldg(qa + 1), x[2] = __ldg(qb), x[3] = __ldg(qb + 1);
  };
  auto ldw = [&](int rr, int j, float2 (&wv)[2]) {
    const float* wr = wq + (size_t)(tr0 + rr) * kIdxHeads + 16 * j;
    wv[0] = __ldg(reinterpret_cast<const float2*>(wr + 2 * t4));
    wv[1] = __ldg(reinterpret_cast<const float2*>(wr + 8 + 2 * t4));
  };
  auto mma = [&](const uint4 (&x)[4], float (&d)[2][2][4]) {
    const uint32_t b0[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
    const uint32_t b1[8] = {x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int k = 0; k < 4; k++) d[u][h][k] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int u = 0; u < 2; u++) {
        mma_e4m3(d[u][0], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b0[2 * kk], b0[2 * kk + 1]);
        mma_e4m3(d[u][1], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b1[2 * kk], b1[2 * kk + 1]);
      }
  };
  // the half's sum T for the lane's own pool: e(h) = w_h·relu(d_h) + w_{h+8}·relu(d_{h+8}), P_t4 = e(2t4) + e(2t4+1)
  // for each of the lane row's 4 pools, then (P0 + P1) + (P2 + P3) across the quad (adds commute)
  auto half_sum = [&](const float (&d)[2][2][4], const float2 (&wv)[2]) {
    float P[4];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float e0 = __fadd_rn(__fmul_rn(wv[0].x, fmaxf(d[u][0][2 * h], 0.f)),
                                   __fmul_rn(wv[1].x, fmaxf(d[u][1][2 * h], 0.f)));
        const float e1 = __fadd_rn(__fmul_rn(wv[0].y, fmaxf(d[u][0][2 * h + 1], 0.f)),
                                   __fmul_rn(wv[1].y, fmaxf(d[u][1][2 * h + 1], 0.f)));
        P[2 * u + h] = __fadd_rn(e0, e1);
      }
    const float r0v = __shfl_xor_sync(kFull, odd ? P[0] : P[1], 1);
    const float r1v = __shfl_xor_sync(kFull, odd ? P[2] : P[3], 1);
    const float q0 = __fadd_rn(odd ? P[1] : P[0], r0v), q1 = __fadd_rn(odd ? P[3] : P[2], r1v);
    const float rv = __shfl_xor_sync(kFull, hi ? q0 : q1, 2);
    return __fadd_rn(hi ? q1 : q0, rv);
  };
  // mode 2: the previous row's appends (its slot's atomic issued a row earlier)
  unsigned pm = 0;
  int pat = 0;
  uint32_t pk = 0;
  size_t prow = 0;
  const unsigned lt = (1u << lane) - 1;
  auto finish = [&](int rr, float T0v, float T1v) {
    const int r = tr0 + rr;
    const float v = __fmul_rn(__fadd_rn(T0v, T1v), sown);
    const bool ok = iown < sul[rr];
    if (kMode == 0) {
      if (ok) L[(size_t)(r - r0) * ldl + iown] = v;
    } else if (kMode == 1) {
      if (ok) Lk[(size_t)(r - r0) * ldl + iown] = okey(v);
    } else {
      const uint32_t kv = okey(v);
      const bool keep = ok && key64(kv, gown) >= __ldg(T0 + (r - r0));
      if (pm) {
        const int at = __shfl_sync(kFull, pat, 0);
        if (pm >> lane & 1) {
          const size_t o = prow + at + __popc(pm & lt);
          ck[o] = pk, cg[o] = gown;
        }
      }
      pm = __ballot_sync(kFull, keep);
      pk = kv, prow = (size_t)(r - r0) * cand_ld;
      if (lane == 0 && pm) pat = atomicAdd(cnt + (r - r0), __popc(pm));
    }
  };
  static_assert(kHalves == 2, "two 16-head halves a row");
  uint4 x[4];
  float2 w0[2], w1[2];
  float d0[2][2][4], d1[2][2][4];
  ldx(rs, 0, x), ldw(rs, 0, w0);
  mma(x, d0);
  for (int rr = rs; rr < tn; rr++) {
    ldx(rr, 1, x), ldw(rr, 1, w1);
    mma(x, d1);  // half 1 of row rr
    const float T0v = half_sum(d0, w0);
    if (rr + 1 < tn) {  // half 0 of row rr + 1 (warp-uniform)
      ldx(rr + 1, 0, x), ldw(rr + 1, 0, w0);
      mma(x, d0);
    }
    finish(rr, T0v, half_sum(d1, w1));
  }
  if (kMode == 2 && pm) {
    const int at = __shfl_sync(kFull, pat, 0);
    if (pm >> lane & 1) {
      const size_t o = prow + at + __popc(pm & lt);
      ck[o] = pk, cg[o] = gown;
    }
  }
}

// ---- selection ---------------------------------------------------------------------------------------------------------
// Exact top-K by the unique key (okey(score) << 32 | ~g): radix select, 8-bit digits from the top, stopping once the
// threshold bin is taken whole. Returns T: selected ⇔ key64 ≥ T. Blocks of ≥ 256 threads (multiple of 32).
struct RadixSh {
  int hist[256];
  int wsum[8];
  int bsel, need, hb;
};
template <class KF, class GF>
__device__ uint64_t radix_kth(KF kof, int n, GF gof, int K, RadixSh& sh) {
  uint64_t pre = 0, msk = 0;
  int need = K;
  const int tid = threadIdx.x, lane = tid & 31;
  for (int shift = 56; shift >= 0; shift -= 8) {
    if (tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    for (int b0 = 0; b0 < n; b0 += blockDim.x) {
      const int i = b0 + tid;
      int bin = -1;
      if (i < n) {
        const int g = gof(i);
        if (g >= 0) {
          const uint64_t k = key64(kof(i), g);
          if ((k & msk) == pre) bin = int((k >> shift) & 255);
        }
      }
      const unsigned m = __match_any_sync(kFull, bin);
      if (bin >= 0 && lane == __ffs(m) - 1) atomicAdd(&sh.hist[bin], __popc(m));
    }
    __syncthreads();
    int v = 0, h = 0;
    if (tid < 256) {
      h = sh.hist[255 - tid], v = h;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(kFull, v, o);
        if (lane >= o) v += u;
      }
      if (lane == 31) sh.wsum[tid >> 5] = v;
    }
    __syncthreads();
    if (tid < 256) {
      int base = 0;
      for (int j = 0; j < (tid >> 5); j++) base += sh.wsum[j];
      const int incl = base + v, excl = incl - h;
      if (incl >= need && excl < need) sh.bsel = 255 - tid, sh.need = need - excl, sh.hb = h;
    }
    __syncthreads();
    const int b = sh.bsel;
    need = sh.need;
    pre |= uint64_t(b) << shift, msk |= uint64_t(255) << shift;
    const bool done = sh.hb == need;
    __syncthreads();
    if (done) break;
  }
  return pre;
}

// exclusive block scan of one int a thread (512 threads); *total = the sum
__device__ int block_excl(int v, int* wsum, int* total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(kFull, x, o);
    if (lane >= o) x += u;
  }
  if (lane == 31) wsum[w] = x;
  __syncthreads();
  int base = 0, all = 0;
  for (int j = 0; j < 16; j++) {
    if (j < w) base += wsum[j];
    all += wsum[j];
  }
  *total = all;
  __syncthreads();
  return base + x - v;
}

__device__ __forceinline__ void list_tail(IdxCand* o, int cnt) {
  for (int i = cnt + threadIdx.x; i < kIdxList; i += blockDim.x) o[i] = {0u, INT_MAX};
}
// entries of a sorted list before the first unused one
__device__ __forceinline__ int list_count(const IdxCand* a) {
  int lo = 0, hi = kIdxList;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (a[mid].g != INT_MAX) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// dense path level 0: grid (chunks of 8192 local pools, rows) → lists [row][chunk][512], g ascending
constexpr int kC0 = 8192;
constexpr int kFan = 8;
template <bool PDL = false>
__global__ void __launch_bounds__(512) k_sel0(const float* __restrict__ L, int ldl, const IdxSeq* __restrict__ seqs,
                                              int B, int r0, IdxCache c, IdxCand* __restrict__ out, int nch) {
  pdl_enter<PDL>();
  __shared__ uint32_t sk[kC0];
  __shared__ RadixSh sh;
  __shared__ int wsum[16];
  const int r = r0 + blockIdx.y, ch = blockIdx.x, tid = threadIdx.x;
  IdxCand* o = out + ((size_t)blockIdx.y * nch + ch) * kIdxList;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : row_local(seqs[si].pos0 + r - seqs[si].row0, c.rank, c.nrank);
  const int lo = ch * kC0, n = max(0, min(kC0, ul - lo)), K = min(kIdxTop, n);
  const float* Lr = L + (size_t)blockIdx.y * ldl + lo;
  for (int i = tid; i < n; i += 512) sk[i] = okey(Lr[i]);
  __syncthreads();
  const int rank = c.rank, nrank = c.nrank;
  auto gof = [=](int i) { return idx_global(lo + i, rank, nrank); };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = n > K ? radix_kth(kof, n, gof, K, sh) : 0;
  constexpr int kPer = kC0 / 512;
  int cn = 0;
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    cn += i < n && key64(sk[i], gof(i)) >= T;
  }
  int total;
  int pos = block_excl(cn, wsum, &total);
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    if (i < n && key64(sk[i], gof(i)) >= T) o[pos++] = {sk[i], gof(i)};
  }
  list_tail(o, total);
}

// merge ≤ kFan sorted lists (row r: list l at in + r·rs + l·ls) → the top min(512, Σ counts), g ascending.
// Final: the token list idx [row][kIdxLd] + cnt instead (positions from seqs; rows with U ≤ 512: every token).
template <bool kFinal, bool PDL = false>
__global__ void __launch_bounds__(512) k_merge(const IdxCand* __restrict__ in, long rs, long ls, int nin,
                                               IdxCand* __restrict__ out, int nout, const IdxSeq* __restrict__ seqs,
                                               int B, int* __restrict__ idx, int* __restrict__ cntout) {
  pdl_enter<PDL>();
  __shared__ uint32_t sk[kFan * kIdxList];
  __shared__ int sg[kFan * kIdxList];
  __shared__ short pre[kFan][kIdxList + 1];
  __shared__ int cnt[kFan];
  __shared__ RadixSh sh;
  const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int p = -1, U = 0;
  if (kFinal) {
    const int si = find_seq(seqs, B, row);
    p = si < 0 ? -1 : seqs[si].pos0 + row - seqs[si].row0;
    U = p < 0 ? 0 : (p + 1) / kIdxPool;
    if (U <= kIdxTop) {  // every token 0 … p (none when the row is padding)
      int* orow = idx + (size_t)row * kIdxLd;
      for (int i = tid; i < kIdxLd; i += 512) orow[i] = i <= p ? i : -1;
      if (tid == 0) cntout[row] = p + 1;
      return;
    }
  }
  const int l0 = kFan * blockIdx.x, nl = min(kFan, nin - l0);
  if (tid < kFan) cnt[tid] = tid < nl ? list_count(in + row * rs + (l0 + tid) * ls) : 0;
  __syncthreads();
  for (int i = tid; i < kFan * kIdxList; i += 512) {
    const int li = i / kIdxList, j = i % kIdxList;
    if (li < nl && j < cnt[li]) {
      const IdxCand e = in[row * rs + (l0 + li) * ls + j];
      sk[i] = e.key, sg[i] = e.g;
    } else {
      sk[i] = 0, sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  int total = 0;
  for (int j = 0; j < kFan; j++) total += cnt[j];
  const int K = min(kIdxTop, total);
  auto gof = [&](int i) { return sg[i] == INT_MAX ? -1 : sg[i]; };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = total > K ? radix_kth(kof, nl * kIdxList, gof, K, sh) : 0;
  // per-list exclusive prefix of the selected (warp per list, 16 entries a lane)
  if (w < nl) {
    int cn = 0;
    bool f[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int i = w * kIdxList + 16 * lane + j;
      f[j] = sg[i] != INT_MAX && key64(sk[i], sg[i]) >= T;
      cn += f[j];
    }
    int x = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kFull, x, o);
      if (lane >= o) x += u;
    }
    int e = x - cn;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      pre[w][16 * lane + j] = short(e);
      e += f[j];
    }
    if (lane == 31) pre[w][kIdxList] = short(x);
  }
  __syncthreads();
  int* orow = kFinal ? idx + (size_t)row * kIdxLd : nullptr;
  IdxCand* olist = kFinal ? nullptr : out + ((size_t)row * nout + blockIdx.x) * kIdxList;
  for (int i = tid; i < nl * kIdxList; i += 512) {
    const int li = i / kIdxList, j = i % kIdxList, g = sg[i];
    if (g == INT_MAX || key64(sk[i], g) < T) continue;
    int pos = pre[li][j];
    for (int m = 0; m < nl; m++) {
      if (m == li) continue;
      int lo = 0, hi = cnt[m];  // lower_bound of g in list m
      const int* a = sg + m * kIdxList;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < g) lo = mid + 1;
        else hi = mid;
      }
      pos += pre[m][lo];
    }
    if (kFinal) reinterpret_cast<int4*>(orow)[pos] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
    else olist[pos] = {sk[i], g};
  }
  if (kFinal) {
    for (int i = 4 * K + tid; i < kIdxLd; i += 512) {
      const int tk = 4 * U + i - 4 * K;
      orow[i] = tk <= p ? tk : -1;
    }
    if (tid == 0) cntout[row] = 4 * K + (p + 1 - 4 * U);
  } else {
    list_tail(olist, K);
  }
}

// ---- sampled-bound path (HY4 P330): T0 and the candidates' top K -----------------------------------------------------
// sample keys Lk [rows][ldl] → T0 = the 512th largest key64 of the row's sample (0 when it has ≤ 512); cnt = 0
__global__ void __launch_bounds__(256) k_t0(const uint32_t* __restrict__ Lk, int ldl, const IdxSeq* __restrict__ seqs,
                                            int B, int r0, IdxCache c, int st, uint64_t* __restrict__ T0,
                                            int* __restrict__ cnt) {
  __shared__ RadixSh sh;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : row_local(seqs[si].pos0 + r - seqs[si].row0, c.rank, c.nrank);
  const int n = sample_count(ul, st);
  if (tid == 0) cnt[blockIdx.x] = 0;
  if (n <= kIdxTop) {
    if (tid == 0) T0[blockIdx.x] = 0;
    return;
  }
  const int rank = c.rank, nrank = c.nrank;
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  auto gof = [=](int i) { return idx_global(sample_lg(i, st), rank, nrank); };
  auto kof = [=](int i) { return kr[i]; };
  const uint64_t T = radix_kth(kof, n, gof, kIdxTop, sh);
  if (tid == 0) T0[blockIdx.x] = T;
}
// candidates ck / cg [rows][ld] (cnt each) → the top K by key64, sorted by g (bitonic over 512, pads INT_MAX) → list
__global__ void __launch_bounds__(256) k_csel(const uint32_t* __restrict__ ck, const int* __restrict__ cg, long ld,
                                              const int* __restrict__ cnt, const IdxSeq* __restrict__ seqs, int B,
                                              int r0, IdxCache c, IdxCand* __restrict__ out) {
  __shared__ RadixSh sh;
  __shared__ uint32_t sk[kIdxList];
  __shared__ int sg[kIdxList];
  __shared__ int nsel;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : row_local(seqs[si].pos0 + r - seqs[si].row0, c.rank, c.nrank);
  const int K = min(kIdxTop, ul), cn = cnt[blockIdx.x];
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  auto gof = [=](int i) { return gr[i]; };
  auto kof = [=](int i) { return kr[i]; };
  const uint64_t T = cn > K ? radix_kth(kof, cn, gof, K, sh) : 0;
  if (tid == 0) nsel = 0;
  __syncthreads();
  for (int i = tid; i < cn; i += 256) {
    const uint32_t k = kr[i];
    const int g = gr[i];
    if (key64(k, g) >= T) {
      const int at = atomicAdd(&nsel, 1);
      sk[at] = k, sg[at] = g;
    }
  }
  __syncthreads();
  for (int i = K + tid; i < kIdxList; i += 256) sk[i] = 0, sg[i] = INT_MAX;
  __syncthreads();
  for (int k = 2; k <= kIdxList; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int h = 0; h < kIdxList / 256; h++) {
        const int i = tid + 256 * h, ixj = i ^ j;
        if (ixj > i) {
          const bool up = (i & k) == 0;
          const int a = sg[i], b = sg[ixj];
          if ((a > b) == up) {
            sg[i] = b, sg[ixj] = a;
            const uint32_t t = sk[i];
            sk[i] = sk[ixj], sk[ixj] = t;
          }
        }
      }
      __syncthreads();
    }
  IdxCand* o = out + (size_t)blockIdx.x * kIdxList;
  for (int i = tid; i < K; i += 256) o[i] = {sk[i], sg[i]};
  list_tail(o, K);
}

// ---- MMA probe (tests): q8 [n][8][128], k8 [n][16][128] (MMA order) → d [n][3][16][8]: plain, block-scaled, roles
// swapped (q as A: 8 heads + 8 zero rows; keys as B, two MMAs of 8), each the 4-step chain from 0 -----------------
__global__ void k_mma_probe(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k8, float* __restrict__ d) {
  const int n = blockIdx.x, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const uint4* pa = reinterpret_cast<const uint4*>(k8 + ((size_t)n * 16 + g) * 128 + 32 * t4);
  const uint4* pb = reinterpret_cast<const uint4*>(k8 + ((size_t)n * 16 + g + 8) * 128 + 32 * t4);
  const uint4* pq = reinterpret_cast<const uint4*>(q8 + ((size_t)n * 8 + g) * 128 + 32 * t4);
  const uint4 a0 = pa[0], a1 = pa[1], b0 = pb[0], b1 = pb[1], q0 = pq[0], q1 = pq[1];
  const uint32_t ka[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const uint32_t kb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  const uint32_t qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float dp[4] = {0.f, 0.f, 0.f, 0.f}, dm[4] = {0.f, 0.f, 0.f, 0.f}, ds0[4] = {0.f, 0.f, 0.f, 0.f},
        ds1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    mma_e4m3(dp, ka[2 * kk], kb[2 * kk], ka[2 * kk + 1], kb[2 * kk + 1], qq[2 * kk], qq[2 * kk + 1]);
    mma_mx_e4m3(dm, ka[2 * kk], kb[2 * kk], ka[2 * kk + 1], kb[2 * kk + 1], qq[2 * kk], qq[2 * kk + 1]);
    mma_e4m3(ds0, qq[2 * kk], 0u, qq[2 * kk + 1], 0u, ka[2 * kk], ka[2 * kk + 1]);
    mma_e4m3(ds1, qq[2 * kk], 0u, qq[2 * kk + 1], 0u, kb[2 * kk], kb[2 * kk + 1]);
  }
  float* o = d + (size_t)n * 3 * 128;
  // keys as A: rows = keys g / g + 8, cols = heads 2t4, 2t4 + 1
  o[g * 8 + 2 * t4] = dp[0], o[g * 8 + 2 * t4 + 1] = dp[1], o[(g + 8) * 8 + 2 * t4] = dp[2], o[(g + 8) * 8 + 2 * t4 + 1] = dp[3];
  o += 128;
  o[g * 8 + 2 * t4] = dm[0], o[g * 8 + 2 * t4 + 1] = dm[1], o[(g + 8) * 8 + 2 * t4] = dm[2], o[(g + 8) * 8 + 2 * t4 + 1] = dm[3];
  o += 128;
  // q as A: row = head g, cols = keys 2t4, 2t4 + 1 (ds0) and 8 + 2t4, 9 + 2t4 (ds1) → stored [key][head]
  o[(2 * t4) * 8 + g] = ds0[0], o[(2 * t4 + 1) * 8 + g] = ds0[1];
  o[(8 + 2 * t4) * 8 + g] = ds1[0], o[(9 + 2 * t4) * 8 + g] = ds1[1];
}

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

// sample page stride (HY4 P330, measured there at 128K … 512K, 4096 rows): the least pow2 ≥ 4 with a sample of
// ≤ 132 pages, ≥ 16 above 34K local pools
int stride_for(int nmax) {
  if (g_stride) return g_stride;
  const int pages = (nmax + 63) >> 6;
  int st = nmax > 34816 ? 16 : 4;
  while ((pages + st - 1) / st > 132) st <<= 1;
  return st;
}
constexpr int kMinN = 12288;  // the sampled path from this many local pools (prefill kind, M > 64)

struct Plan {
  bool sampled;
  int nmax, ldl, nch, nch1;  // dense
  int st, ldk, ldc;          // sampled
  size_t per_row;
};
Plan plan(int M, int max_pos, int rank, int nrank, bool prefill) {
  Plan p{};
  p.nmax = std::max(1, row_local(max_pos, rank, nrank));
  p.sampled = g_path >= 0 ? g_path == 1 : (prefill && M > 64 && p.nmax >= kMinN);
  if (p.sampled) {
    p.st = stride_for(p.nmax);
    p.ldk = round_up(sample_count(p.nmax, p.st), 4);
    p.ldc = round_up(p.nmax, 2);
    p.per_row = size_t(p.ldk) * 4 + size_t(p.ldc) * sizeof(IdxCand) + 16;
  } else {
    p.ldl = round_up(p.nmax, kCG);
    p.nch = cdiv(p.nmax, kC0);
    p.nch1 = p.nch > 1 ? cdiv(p.nch, kFan) : 0;
    p.per_row = size_t(p.ldl) * 4 + size_t(p.nch + p.nch1) * kIdxList * sizeof(IdxCand);
  }
  return p;
}

template <int kMode>
void score(dim3 grid, cudaStream_t s, const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows,
           IdxCache c, int st, float* L, uint32_t* Lk, int ldl, const uint64_t* T0, int* cnt, uint32_t* ck, int* cg,
           long cand_ld) {
  k_score<kMode><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, rows, c, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
}

}  // namespace

// ---- host --------------------------------------------------------------------------------------------------------------
void idx_weights(const bf16* x, int M, const IdxW& w, float* out, cudaStream_t s) {
  if (M <= 0) return;
  if (M <= 64) k_hw_dec<<<dim3(kIdxHeads, cdiv(M, kHwRows)), 32, 0, s>>>(x, M, w.wp, out);
  else k_hw<4, 16><<<dim3(cdiv(M, 64), kIdxHeads / 16), 256, 0, s>>>(x, M, w.wp, out);
}

void idx_query(const bf16* q, const float* w, int M, uint8_t* q8, float* wq, cudaStream_t s) {
  if (M <= 0) return;
  k_query<<<cdiv(M * kIdxHeads, 4), 128, 0, s>>>(q, w, M, q8, wq);
}

void idx_kpool(const bf16* kraw, const bf16* gate, const IdxSeq* seqs, int B, int M, const IdxW& w, IdxCache c,
               cudaStream_t s) {
  if (B <= 0 || M <= 0) return;
  const int nslot = (M + 3 * B) / kIdxPool;
  if (nslot > 0) k_pool<<<cdiv(nslot, 4), 128, 0, s>>>(kraw, gate, seqs, B, nslot, w, c);
  k_ring<<<dim3(B, kIdxRing / 4), 128, 0, s>>>(kraw, gate, seqs, w, c);
}

int idx_score_ld(int max_pos, int rank, int nrank) {
  return round_up(std::max(1, row_local(max_pos, rank, nrank)), kCG);
}

void idx_score(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
               IdxCache c, float* L, int ldl, cudaStream_t s) {
  const int ul = row_local(max_pos, c.rank, c.nrank);
  if (rows <= 0 || ul <= 0) return;
  score<0>(dim3(cdiv(ul, kCG), cdiv(rows, kCR) + B), s, q8, wq, seqs, B, r0, rows, c, 1, L, nullptr, ldl, nullptr,
           nullptr, nullptr, nullptr, 0);
}

size_t idx_ws_bytes(int rows, int max_pos, int nrank, bool prefill) {
  size_t m = 0;
  for (int r = 0; r < nrank; r++) m = std::max(m, plan(rows, max_pos, r, nrank, prefill).per_row);
  return m * size_t(std::max(rows, 1));
}

void idx_select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, bool prefill,
                IdxCache c, IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s) {
  if (M <= 0) return;
  const Plan p = plan(M, max_pos, c.rank, c.nrank, prefill);
  const int P = int(std::min<size_t>(M, ws_bytes / p.per_row));
  if (P < 1) qlog::fail("indexer", "workspace %zu B < one row (%zu B)", ws_bytes, p.per_row);
  char* w = static_cast<char*>(ws);
  if (p.sampled) {
    uint64_t* T0 = reinterpret_cast<uint64_t*>(w);
    int* cnt = reinterpret_cast<int*>(w + size_t(P) * 8);
    uint32_t* ck = reinterpret_cast<uint32_t*>(w + size_t(P) * 16);
    int* cg = reinterpret_cast<int*>(ck + size_t(P) * p.ldc);
    uint32_t* Lk = reinterpret_cast<uint32_t*>(cg + size_t(P) * p.ldc);
    const int ns = sample_count(p.nmax, p.st);
    for (int r0 = 0; r0 < M; r0 += P) {
      const int rows = std::min(P, M - r0);
      const int ty = cdiv(rows, kCR) + B;
      score<1>(dim3(cdiv(ns, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, Lk, p.ldk, nullptr, nullptr,
               nullptr, nullptr, 0);
      k_t0<<<rows, 256, 0, s>>>(Lk, p.ldk, seqs, B, r0, c, p.st, T0, cnt);
      score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck,
               cg, p.ldc);
      k_csel<<<rows, 256, 0, s>>>(ck, cg, p.ldc, cnt, seqs, B, r0, c, cand + (size_t)r0 * kIdxList);
    }
    return;
  }
  float* L = reinterpret_cast<float*>(w);
  IdxCand* la = reinterpret_cast<IdxCand*>(w + size_t(P) * p.ldl * 4);
  IdxCand* lb = la + size_t(P) * p.nch * kIdxList;
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    score<0>(dim3(cdiv(p.nmax, kCG), cdiv(rows, kCR) + B), s, q8, wq, seqs, B, r0, rows, c, 1, L, nullptr, p.ldl,
             nullptr, nullptr, nullptr, nullptr, 0);
    IdxCand* o0 = p.nch == 1 ? cand + (size_t)r0 * kIdxList : la;
    k_sel0<<<dim3(p.nch, rows), 512, 0, s>>>(L, p.ldl, seqs, B, r0, c, o0, p.nch);
    IdxCand *in = la, *nx = lb;
    for (int n = p.nch; n > 1;) {
      const int no = cdiv(n, kFan);
      IdxCand* o = no == 1 ? cand + (size_t)r0 * kIdxList : nx;
      k_merge<false><<<dim3(no, rows), 512, 0, s>>>(in, long(n) * kIdxList, kIdxList, n, o, no, seqs, B, nullptr,
                                                    nullptr);
      std::swap(in, nx);
      n = no;
    }
  }
}

void idx_merge(const IdxCand* cand, int nrank, const IdxSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s) {
  if (M <= 0) return;
  k_merge<true><<<dim3(1, M), 512, 0, s>>>(cand, kIdxList, long(M) * kIdxList, nrank, nullptr, 1, seqs, B, idx, cnt);
}

void idx_force_path(int path, int stride) { g_path = path, g_stride = stride; }

void idx_mma_probe(const uint8_t* q8, const uint8_t* k8, int n, float* d, cudaStream_t s) {
  k_mma_probe<<<n, 32, 0, s>>>(q8, k8, d);
}

void idx_knorm(const bf16* kraw, int M, const IdxW& w, bf16* kn, cudaStream_t s) {
  if (M > 0) k_knorm<<<cdiv(M, 4), 128, 0, s>>>(kraw, M, w, kn);
}

}  // namespace glm53f
