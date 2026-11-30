// mhc.cu — GLM mHC kernels (contract, arithmetic and the GLM / ERNIE differences: mhc.h). Ported from ERNIE's laddered
// mHC kernels (P050 / P051 / P106 / P107 / P164 / P192 schedules) with GLM's numerics and a bf16 fn in quads.
// Every kernel computes each value with the same helper functions below (post1, col1, chains, coeffs, the collapse
// reduction), so all schedules give the base's bits within a Kind (tests/test_mhc.py).
#include "kernels/mhc/mhc.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "model/patches.h"

namespace glm53f::mhc {

namespace {

constexpr int kChunks = 64;              // the fixed fp32 fold: 64 chunk partials
constexpr int kCh = kHidden / kChunks;   // 64 dims h a chunk
constexpr int kCq = kStreams * kCh;      // 256 x_q a chunk (q = 4h + j)
constexpr int kOut = kMix + 1;           // 25 partial rows: the mixer rows + Σx²
constexpr int kQuads = kCq / 4;          // fn quads a chunk (a quad = the 4 streams of one dim)
constexpr int kQuadsB = kCh / 4;         // layer 0: 16 quads of 4 dims
constexpr uint32_t kWBytes = kQuads * kMix * 8;     // 12288: a chunk's bf16 fn
constexpr uint32_t kWBytesB = kQuadsB * kMix * 16;  // 6144: a chunk's fp32 broadcast fn
constexpr int kNT = 288;                 // 8 collapse warps (256 threads × 16 dims) + the coefficient warp
constexpr int kPass = 16;                // rows a pass through the x buffer (dec / mid)
constexpr int kXs = kCq + 4;             // x row stride (floats), row-parallel loads conflict-free
constexpr int kDecRB = 128;              // dec kind: rows a chunk CTA (more rows: more row blocks, same chains)
constexpr int kPfRB = 16;                // prefill: rows a block (k_pf, and the pre / layer-0 pre's chunk CTAs)
constexpr int kPfNB = 2;                 // k_pf: row blocks a CTA
constexpr int kPfNT = 256;
// the partial workspace: absolute row m's partial of chunk c at ws_off(c, m) — regions of 16 rows × 25 floats per
// (row block m / 16, chunk), each padded to 13 lines of 128 B (a block's partials own whole lines)
constexpr int kWsReg = 416;              // floats a region (16 × 25 = 400, padded)
static_assert(kWsReg * 4 % 128 == 0 && kWsReg >= kPfRB * kOut, "workspace regions: whole lines");
static_assert(kStreams == 4, "post / comb lane maps assume 4 streams (comb's 16 entries on 16 lanes; a fn quad = 4 streams)");
static_assert(kHidden == 256 * 16, "collapse layout: 256 threads × 16 dims");
static_assert(kCh == 64, "units of 8 dims: 8 a row a chunk");
static_assert(kOut <= 32, "a lane a partial row");

float* g_ws = nullptr;        // chunk partials (ws_off)
int g_rows = 0;
unsigned* g_cnt = nullptr;    // k_pf tickets, at a block's first absolute row (0 between calls)
unsigned* g_ep = nullptr;     // k_dec1 arrival counters, at a call's first absolute row (+64 a call, never reset)
bool g_base = false;
bool g_dec1_ok = false;      // k_dec1's grid fits one wave with room (reserve)
int g_pf_nb = 4;              // P651: row blocks a CTA (G53_MHC_PF_NB 2 / 4)

__host__ __device__ __forceinline__ size_t ws_off(int c, int m) {
  return (size_t(m >> 4) * kChunks + c) * kWsReg + (m & 15) * kOut;
}
size_t ws_floats(int rows) { return size_t((rows + kPfRB - 1) / kPfRB) * kChunks * kWsReg; }

// MODE: 0 pre on a stored R · 1 post + pre, x = r (dec rule) · 2 layer-0 pre on e · 3 post + pre, x = bf16(r) (prefill)
constexpr bool is_post(int mode) { return mode == 1 || mode == 3; }

// ---- arithmetic helpers (the only place each value's expression is written) --------------------------------------
__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);  // .x (low) = a
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float rbf(float a) { return __bfloat162float(__float2bfloat16_rn(a)); }
__device__ __forceinline__ void unpack8(const uint4 u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) f[2 * i] = lo16(w[i]), f[2 * i + 1] = hi16(w[i]);
}
__device__ __forceinline__ float warp_sum(float v) {  // butterfly: every lane ends with the same sum
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }

// post of one element of stream j: post_j · out, then the comb terms of streams i = 0..3 (vLLM's FMA order)
__device__ __forceinline__ float post1(const float (&c)[16], const float (&p)[4], int j, float x0, float x1, float x2,
                                       float x3, float o) {
  float v = __fmul_rn(p[j], o);
  v = __fmaf_rn(c[j], x0, v);
  v = __fmaf_rn(c[4 + j], x1, v);
  v = __fmaf_rn(c[8 + j], x2, v);
  return __fmaf_rn(c[12 + j], x3, v);
}
// the collapse of one dim: Σ_i pre_i · R'_i as an FMA chain from pre_0 · R'_0 (tilelang's ol += pre · x)
__device__ __forceinline__ float col1(const float (&pre)[4], float x0, float x1, float x2, float x3) {
  float v = __fmul_rn(pre[0], x0);
  v = __fmaf_rn(pre[1], x1, v);
  v = __fmaf_rn(pre[2], x2, v);
  return __fmaf_rn(pre[3], x3, v);
}
// the mixer's RMS factor from Σx² (D = 16384; layer 0: 4096)
template <int MODE>
__device__ __forceinline__ float mix_factor(float y24) {
  return rsqrtf(__fadd_rn(__fdiv_rn(y24, float(MODE == 2 ? kHidden : kHcDim)), kRmsEps));
}
__device__ __forceinline__ float pre_of(float y, float f, float s0, float b) {
  return __fadd_rn(sigm(__fmaf_rn(__fmul_rn(y, f), s0, b)), kHcEps);
}

// One row's post (lanes L < 4 meaningful) and comb element L = lane & 15 on 16 lanes; hb = 0 or 16: the lane half
// holding this row (a warp may run two rows). vm: the row's y[25] (shared), f: its factor. All 32 lanes call it.
__device__ __forceinline__ void coeffs(const float* vm, float f, const float* __restrict__ sb, int hb, float& po,
                                       float& cm) {
  const unsigned full = 0xffffffffu;
  const int lane = threadIdx.x & 31, L = lane & 15, i4 = L & ~3, jc = L & 3;
  po = __fmul_rn(sigm(__fmaf_rn(__fmul_rn(vm[4 + (lane & 3)], f), sb[25], sb[4 + (lane & 3)])), kPostMult);
  const float l = __fmaf_rn(__fmul_rn(vm[8 + L], f), sb[26], sb[8 + L]);
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < 4; k++) mx = fmaxf(mx, __shfl_sync(full, l, hb + i4 + k));
  const float e = expf(__fsub_rn(l, mx));
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) s = __fadd_rn(s, __shfl_sync(full, e, hb + i4 + k));
  cm = __fadd_rn(__fdiv_rn(e, s), kHcEps);
  auto colnorm = [&] {
    const float c0 = __shfl_sync(full, cm, hb + jc), c1 = __shfl_sync(full, cm, hb + 4 + jc);
    const float c2 = __shfl_sync(full, cm, hb + 8 + jc), c3 = __shfl_sync(full, cm, hb + 12 + jc);
    cm = __fdiv_rn(cm, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3), kHcEps));
  };
  auto rownorm = [&] {
    const float c0 = __shfl_sync(full, cm, hb + i4), c1 = __shfl_sync(full, cm, hb + i4 + 1);
    const float c2 = __shfl_sync(full, cm, hb + i4 + 2), c3 = __shfl_sync(full, cm, hb + i4 + 3);
    cm = __fdiv_rn(cm, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3), kHcEps));
  };
  colnorm();
#pragma unroll 1
  for (int it = 0; it < kSinkhorn - 1; it++) rownorm(), colnorm();
}

// the collapse reduction: per base thread its sequential Σol² (s), warp butterfly, warp 0's butterfly over the 8 warp
// sums. NAMED: barrier 2 over threads 0–255 only (a 9th warp runs beside them).
template <bool NAMED>
__device__ __forceinline__ void bsync() {
  if constexpr (NAMED) asm volatile("bar.sync 2, 256;\n" ::: "memory");
  else __syncthreads();
}
template <bool NAMED>
__device__ __forceinline__ float block_sum256(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  bsync<NAMED>();
  if (l == 0) red[w] = v;
  bsync<NAMED>();
  if (w == 0) {
    v = l < 8 ? red[l] : 0.f;
    v = warp_sum(v);
    if (l == 0) red[0] = v;
  }
  bsync<NAMED>();
  return red[0];
}
__device__ __forceinline__ float norm_rs(float s2) { return rsqrtf(__fadd_rn(__fdiv_rn(s2, float(kHidden)), kNormEps)); }
__device__ __forceinline__ float norm_out(float olb, float rs, float w) { return __fmul_rn(__fmul_rn(olb, rs), w); }

// inp = RMSNorm_w(Σ_j pre_j R'_j) for thread tid's 16 dims (x[j][i]: stream j, dim 16·tid + i; w: its weights).
template <bool NAMED>
__device__ __forceinline__ void collapse(const float (&x)[4][16], const float (&pre)[4], const float (&w)[16], float* red,
                                         bf16* inp_row) {
  float ol[16], s2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    ol[i] = col1(pre, x[0][i], x[1][i], x[2][i], x[3][i]);
    s2 = __fmaf_rn(ol[i], ol[i], s2);
  }
  s2 = block_sum256<NAMED>(s2, red);
  const float rs = norm_rs(s2);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = pack2(norm_out(rbf(ol[2 * i]), rs, w[2 * i]), norm_out(rbf(ol[2 * i + 1]), rs, w[2 * i + 1]));
  uint4* d = reinterpret_cast<uint4*>(inp_row + threadIdx.x * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// a fn quad (q = 4Q … 4Q + 3) of mixer row n: bf16 quads (8 B) or fp32 quads (layer 0's broadcast fn, 16 B)
template <bool F32>
__device__ __forceinline__ float4 fquad(const void* W, int Q, int n) {
  if constexpr (F32) {
    return reinterpret_cast<const float4*>(W)[Q * kMix + n];
  } else {
    const uint2 u = reinterpret_cast<const uint2*>(W)[Q * kMix + n];
    return make_float4(lo16(u.x), hi16(u.x), lo16(u.y), hi16(u.y));
  }
}

// x_q's slot in a row of a chunk (q < 256): each 32-q segment's 8 float4 rotated by the segment index (ERNIE's xsw)
__device__ __forceinline__ int xsw(int q) { return (q & ~31) | ((((q >> 2) + (q >> 5)) & 7) << 2) | (q & 3); }

// ---- PTX ------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(su32(b)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(su32(dst)),
               "l"(src), "r"(bytes), "r"(su32(b))
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred P1;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE;\n bra WAIT;\n"
      " DONE:\n }\n" ::"r"(su32(b)),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* p, unsigned v) {
  unsigned r;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}

struct Args {
  const void* w;     // fnq (bf16 quads) or fnb (MODE 2: fp32 quads)
  const float* sb;   // base[24], scale[3]
  const bf16* nw;    // the fused RMSNorm weight
  bf16* R;           // [M][4][4096]
  const bf16* in;    // MODE 1 / 3: the sublayer output [M][4096]; MODE 2: e [M][4096]
  float* post;       // [M][4]
  float* comb;       // [M][16]
  bf16* inp;         // [M][4096]
  float* ws;         // chunk partials (ws_off of the absolute row wr0 + m)
  unsigned* cnt;     // k_pf tickets (at the absolute row of a block's first row)
  unsigned* ep;      // k_dec1 arrival counters (at wr0)
  int M;
  int wr0;           // the absolute row of the call's row 0 (workspace rows, tickets); the pointers above are at it
};

// ---- the unit: row m, dims h0 … h0 + 7 of a chunk → v (x_q for q = 4(h0 + k) + j at v[4k + j]; MODE 2: v[k] = e) ------
// MODE 1 / 3 write R' (the post) in place, MODE 2 writes R = [e, e, e, e]; chunks own disjoint dims.
template <int MODE>
__device__ __forceinline__ void make_unit(const Args& a, int m, int h0, float (&v)[32]) {
  bf16* r = a.R + (size_t)m * kHcDim;
  if constexpr (is_post(MODE)) {
    float cm[16], p[4], xi[4][8], o[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 c4 = reinterpret_cast<const float4*>(a.comb + (size_t)m * 16)[i];
      cm[4 * i] = c4.x, cm[4 * i + 1] = c4.y, cm[4 * i + 2] = c4.z, cm[4 * i + 3] = c4.w;
    }
    {
      const float4 p4 = *reinterpret_cast<const float4*>(a.post + (size_t)m * 4);
      p[0] = p4.x, p[1] = p4.y, p[2] = p4.z, p[3] = p4.w;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(r + j * kHidden + h0), xi[j]);
    unpack8(*reinterpret_cast<const uint4*>(a.in + (size_t)m * kHidden + h0), o);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t wv[4];
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        const float v0 = post1(cm, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]);
        const float v1 = post1(cm, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]);
        wv[k / 2] = pack2(v0, v1);
        v[4 * k + j] = MODE == 3 ? lo16(wv[k / 2]) : v0;
        v[4 * (k + 1) + j] = MODE == 3 ? hi16(wv[k / 2]) : v1;
      }
      *reinterpret_cast<uint4*>(r + j * kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    }
  } else if constexpr (MODE == 0) {
    float xi[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(r + j * kHidden + h0), xi[j]);
#pragma unroll
    for (int k = 0; k < 8; k++) v[4 * k] = xi[0][k], v[4 * k + 1] = xi[1][k], v[4 * k + 2] = xi[2][k], v[4 * k + 3] = xi[3][k];
  } else {
    const uint4 u = *reinterpret_cast<const uint4*>(a.in + (size_t)m * kHidden + h0);
    unpack8(u, v);
#pragma unroll
    for (int j = 0; j < 4; j++) *reinterpret_cast<uint4*>(r + j * kHidden + h0) = u;
  }
}
// the unit's x into its row of the x buffer (hl = h0 − 64c)
template <int MODE>
__device__ __forceinline__ void store_unit(float* xr, int hl, const float (&v)[32]) {
  if constexpr (MODE == 2) {
#pragma unroll
    for (int k = 0; k < 8; k += 4) *reinterpret_cast<float4*>(xr + hl + k) = make_float4(v[k], v[k + 1], v[k + 2], v[k + 3]);
  } else {
#pragma unroll
    for (int k = 0; k < 8; k++)
      *reinterpret_cast<float4*>(xr + xsw(4 * hl + 4 * k)) = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
  }
}

// ---- the chunk partials: sequential fmaf from 0 over the chunk's q in order ----------------------------------------------
// Rows g0 … g0 + mp − 1 (x in xs[0 … mp − 1]). Warps 0–7: lane n < 24 = mixer row n, R consecutive rows a warp — each
// fn quad loaded once for its R rows, the next quad's loads in flight under the FMAs. Warp 8: Σx² (lane = row).
template <int MODE, int R>
__device__ __forceinline__ void chains(const void* W, const float (*xs)[kXs], const Args& a, int c, int g0, int mp) {
  float* ws = a.ws;
  const int w0 = a.wr0 + g0;  // the absolute row of xs[0]
  constexpr bool F32 = MODE == 2;
  constexpr int NQ = F32 ? kQuadsB : kQuads;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  auto xo = [](int q) { return F32 ? q : xsw(q); };
  if (warp < 8) {
    const int r0 = warp * R;
    if (r0 >= mp || lane >= kMix) return;
    const float* xr[R];
#pragma unroll
    for (int r = 0; r < R; r++) xr[r] = xs[min(r0 + r, mp - 1)];
    float acc[R];
    float4 x[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f, x[r] = *reinterpret_cast<const float4*>(xr[r] + xo(0));
    float4 w = fquad<F32>(W, 0, lane);
#pragma unroll 4
    for (int Q = 0; Q < NQ; Q++) {
      const int Qn = Q + 1 < NQ ? Q + 1 : Q;  // the next quad's loads (the last re-reads its own)
      const float4 wn = fquad<F32>(W, Qn, lane);
      float4 xn[R];
#pragma unroll
      for (int r = 0; r < R; r++) xn[r] = *reinterpret_cast<const float4*>(xr[r] + xo(4 * Qn));
#pragma unroll
      for (int r = 0; r < R; r++) {
        acc[r] = __fmaf_rn(w.x, x[r].x, acc[r]);
        acc[r] = __fmaf_rn(w.y, x[r].y, acc[r]);
        acc[r] = __fmaf_rn(w.z, x[r].z, acc[r]);
        acc[r] = __fmaf_rn(w.w, x[r].w, acc[r]);
      }
      w = wn;
#pragma unroll
      for (int r = 0; r < R; r++) x[r] = xn[r];
    }
#pragma unroll
    for (int r = 0; r < R; r++)
      if (r0 + r < mp) ws[ws_off(c, w0 + r0 + r) + lane] = acc[r];
  } else if (lane < mp) {
    const float* xr = xs[lane];
    float acc = 0.f;
    float4 x = *reinterpret_cast<const float4*>(xr + xo(0));
#pragma unroll 4
    for (int Q = 0; Q < NQ; Q++) {
      const float4 xn = *reinterpret_cast<const float4*>(xr + xo(4 * (Q + 1 < NQ ? Q + 1 : Q)));
      acc = __fmaf_rn(x.x, x.x, acc);
      acc = __fmaf_rn(x.y, x.y, acc);
      acc = __fmaf_rn(x.z, x.z, acc);
      acc = __fmaf_rn(x.w, x.w, acc);
      x = xn;
    }
    ws[ws_off(c, w0 + lane) + kMix] = acc;
  }
}

// ---- base: one CTA (256 threads) per row — the reference schedule (tests) --------------------------------------------
template <int MODE>
__global__ void __launch_bounds__(256) k_base(Args a) {
  constexpr bool F32 = MODE == 2;
  constexpr int K = F32 ? kCh : kCq;  // q a chunk
  extern __shared__ float xs[];       // x_q [16384] (MODE 2: e [4096]), q in order
  __shared__ float P[kChunks][kOut], vmix[kOut], red[8], pre_s[4];
  const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float x[4][16];  // the stored bf16 R' (MODE 2: e) of this thread's 16 dims, for the collapse
#pragma unroll
  for (int c8 = 0; c8 < 2; c8++) {
    const int h0 = tid * 16 + c8 * 8;
    float v[32];
    make_unit<MODE>(a, m, h0, v);
    if constexpr (MODE == 2) {
#pragma unroll
      for (int k = 0; k < 8; k++) xs[h0 + k] = v[k], x[0][c8 * 8 + k] = x[1][c8 * 8 + k] = x[2][c8 * 8 + k] = x[3][c8 * 8 + k] = v[k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++)
#pragma unroll
        for (int j = 0; j < 4; j++) xs[4 * (h0 + k) + j] = v[4 * k + j];
    }
  }
  if constexpr (MODE != 2) {  // the collapse reads the stored R' (written above by this thread)
    const bf16* r = a.R + (size_t)m * kHcDim;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int c8 = 0; c8 < 2; c8++) unpack8(*reinterpret_cast<const uint4*>(r + j * kHidden + tid * 16 + c8 * 8), &x[j][c8 * 8]);
  }
  __syncthreads();
  for (int cc = warp; cc < kChunks; cc += 8)
    if (lane < kOut) {
      const char* wc = reinterpret_cast<const char*>(a.w) + (size_t)cc * (F32 ? kWBytesB : kWBytes);
      float acc = 0.f;
      for (int q = 0; q < K; q++) {
        const float xv = xs[cc * K + q];
        float wv = xv;
        if (lane < kMix) {
          const float4 f4 = fquad<F32>(wc, q >> 2, lane);
          wv = (q & 3) == 0 ? f4.x : (q & 3) == 1 ? f4.y : (q & 3) == 2 ? f4.z : f4.w;
        }
        acc = __fmaf_rn(wv, xv, acc);
      }
      P[cc][lane] = acc;
    }
  __syncthreads();
  if (tid < kOut) {
    float y = P[0][tid];
    for (int c = 1; c < kChunks; c++) y = __fadd_rn(y, P[c][tid]);
    vmix[tid] = y;
  }
  __syncthreads();
  const float f = mix_factor<MODE>(vmix[24]);
  if (warp == 0) {
    float po, cm;
    coeffs(vmix, f, a.sb, 0, po, cm);
    if (lane < 4) a.post[(size_t)m * 4 + lane] = po;
    if (lane < 16) a.comb[(size_t)m * 16 + lane] = cm;
  }
  if (tid < 4) pre_s[tid] = pre_of(vmix[tid], f, a.sb[24], a.sb[tid]);
  __syncthreads();
  float w[16];
  unpack8(*reinterpret_cast<const uint4*>(a.nw + tid * 16), w);
  unpack8(*reinterpret_cast<const uint4*>(a.nw + tid * 16 + 8), w + 8);
  const float pr[4] = {pre_s[0], pre_s[1], pre_s[2], pre_s[3]};
  collapse<false>(x, pr, w, red, a.inp + (size_t)m * kHidden);
}

// ---- dec / mid (and the prefill pre / layer-0 pre): one CTA a chunk over a block of rows, in passes of 16 --------------
// grid (64 chunks, ⌈M / rb⌉ row blocks), kNT threads, programmatic launch. Before griddepcontrol.wait: the chunk's fn
// (one bulk copy), the norm weights / sb (what k_rows reads first) and the rows' residual / post / comb lines into L2
// (prefetches: nothing read). The sublayer output `out` is not prefetched (the all-reduce writes it).
template <int MODE, int R>
__global__ void __launch_bounds__(kNT, 2) k_chunk(Args a, int rb) {
  __shared__ __align__(128) uint8_t W[kWBytes];   // the chunk's fn (MODE 2: 6 KB used)
  __shared__ __align__(16) float xs[kPass][kXs];  // x_q of a pass's rows
  __shared__ __align__(8) uint64_t bar;
  const int c = blockIdx.x, tid = threadIdx.x;
  const int b0 = blockIdx.y * rb, MB = min(rb, a.M - b0);
  if (tid == 0) {
    mbar_init(&bar);
    const uint32_t wb = MODE == 2 ? kWBytesB : kWBytes;
    tma_load(W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, wb, &bar);
  } else if (tid == 32) {
    prefetch_l2(a.nw + c * 64);
    if (c == 0) prefetch_l2(a.sb);
    if (c == 1) prefetch_l2(a.sb + 26);
  } else if (is_post(MODE) && tid > 32 && tid < 64) {  // comb [rows][16], post [rows][4]
    const int nc = (MB * 16 + 31) / 32, np = (MB * 4 + 31) / 32;
    for (int i = tid - 33; i < nc + np; i += 31)
      prefetch_l2(i < nc ? a.comb + (size_t)b0 * 16 + i * 32 : a.post + (size_t)b0 * 4 + (i - nc) * 32);
  } else if (tid >= 64) {  // this chunk's residual lines (128 B a row and stream; MODE 2: e's line)
    for (int i = tid - 64; i < 4 * MB; i += kNT - 64) {
      const int m = b0 + (i >> 2), j = i & 3;
      if constexpr (MODE == 2) {
        if (j == 0) prefetch_l2(a.in + (size_t)m * kHidden + c * kCh);
      } else {
        prefetch_l2(a.R + (size_t)m * kHcDim + j * kHidden + c * kCh);
      }
    }
  }
  griddep_wait();  // R, out, post, comb come from the previous kernels
  const int hl = (tid & 7) * 8, h0 = c * kCh + hl;
  for (int p0 = 0; p0 < MB; p0 += kPass) {
    const int mp = min(kPass, MB - p0);
    if (p0) __syncthreads();  // the previous pass's chains have read xs
    if (tid < 8 * mp) {
      float v[32];
      make_unit<MODE>(a, b0 + p0 + (tid >> 3), h0, v);
      store_unit<MODE>(xs[tid >> 3], hl, v);
    }
    __syncthreads();
    if (p0 == 0) mbar_wait(&bar, 0);
    chains<MODE, R>(W, xs, a, c, b0 + p0, mp);
  }
  griddep_launch();  // k_rows (its prologue: the norm weights) under the chains' tail
}

// ---- the row finish (k_rows): one CTA a row, programmatic dependent of k_chunk ----------------------------------------
struct Wts {
  float w[16], s24, sbi[4];  // collapse warps
};
__device__ __forceinline__ void load_wts(const Args& a, Wts& t) {
  if (threadIdx.x < 256) {
    unpack8(*reinterpret_cast<const uint4*>(a.nw + threadIdx.x * 16), t.w);
    unpack8(*reinterpret_cast<const uint4*>(a.nw + threadIdx.x * 16 + 8), t.w + 8);
    t.s24 = a.sb[24];
#pragma unroll
    for (int i = 0; i < 4; i++) t.sbi[i] = a.sb[i];
  }
}

// one row's finish (k_rows' CTA, k_dec1's finishers; kNT threads): the 64 partials folded in chunk order, the
// coefficients on warp 8, pre + the collapse on warps 0–7. part: 64 × 25 floats, vmix / red: shared.
template <int MODE>
__device__ __forceinline__ void row_finish(const Args& a, int m, const Wts& t, float* part, float* vmix, float* red) {
  const int tid = threadIdx.x;
  constexpr int PER = (kChunks * kOut + kNT - 1) / kNT;
  float pv[PER];
#pragma unroll
  for (int k = 0; k < PER; k++) {
    const int i = tid + k * kNT;
    pv[k] = i < kChunks * kOut ? __ldcg(a.ws + ws_off(i / kOut, a.wr0 + m) + i % kOut) : 0.f;
  }
#pragma unroll
  for (int k = 0; k < PER; k++)
    if (tid + k * kNT < kChunks * kOut) part[tid + k * kNT] = pv[k];
  __syncthreads();
  if (tid < kOut) {
    float y = part[tid];
    for (int c = 1; c < kChunks; c++) y = __fadd_rn(y, part[c * kOut + tid]);
    vmix[tid] = y;
  }
  __syncthreads();
  const float f = mix_factor<MODE>(vmix[24]);
  if (tid >= 256) {  // warp 8: post (lanes 0–3) and comb (lane L = element L; lanes 16–31 duplicate)
    float po, cm;
    coeffs(vmix, f, a.sb, 0, po, cm);
    const int lane = tid & 31;
    if (lane < 4) a.post[(size_t)m * 4 + lane] = po;
    if (lane < 16) a.comb[(size_t)m * 16 + lane] = cm;
  } else {
    float pre[4];
#pragma unroll
    for (int i = 0; i < 4; i++) pre[i] = pre_of(vmix[i], f, t.s24, t.sbi[i]);
    float x[4][16];
    if constexpr (MODE == 2) {
      float e[16];
      const bf16* er = a.in + (size_t)m * kHidden + tid * 16;
      unpack8(__ldcg(reinterpret_cast<const uint4*>(er)), e);
      unpack8(__ldcg(reinterpret_cast<const uint4*>(er + 8)), e + 8);
#pragma unroll
      for (int i = 0; i < 16; i++) x[0][i] = x[1][i] = x[2][i] = x[3][i] = e[i];
    } else {
      const bf16* r = a.R + (size_t)m * kHcDim;
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int c8 = 0; c8 < 2; c8++)
          unpack8(__ldcg(reinterpret_cast<const uint4*>(r + j * kHidden + tid * 16 + c8 * 8)), &x[j][c8 * 8]);
    }
    collapse<true>(x, pre, t.w, red, a.inp + (size_t)m * kHidden);
  }
}

template <int MODE>
__global__ void __launch_bounds__(kNT) k_rows(Args a) {
  __shared__ float vmix[kOut], red[8], part[kChunks * kOut];
  Wts t;
  load_wts(a, t);
  griddep_wait();
  griddep_launch();  // the next kernel's prologue (its fn / weight copies) under this finish
  row_finish<MODE>(a, blockIdx.x, t, part, vmix, red);
}

// ---- dec / mid in one launch (P650 mhc_dec1; M ≤ 128): k_chunk's 64 chunk CTAs over all rows, then the last
// F = min(M, 64) CTAs to arrive finish the rows — finisher i (arrival 64 − F + i) rows i, i + F, … with k_rows' finish
// (row_finish), once all 64 have arrived (an arrival counter a call: +64 a call, never reset; the last arrival never
// waits). The waiting finishers spin only on CTAs of the same one-wave grid that already passed griddepcontrol.wait or
// are yet to be scheduled — the dependents launch only after every CTA has triggered or exited, so they cannot hold
// the slots those need. Same chains, same finish: bitwise the two launches (k_chunk + k_rows).
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <int MODE, int R>
__global__ void __launch_bounds__(kNT, 2) k_dec1(Args a) {
  __shared__ __align__(128) uint8_t W[kWBytes];   // the chunk's fn (MODE 2: 6 KB used)
  __shared__ __align__(16) float xs[kPass][kXs];  // x_q of a pass's rows; in the finish: the row's 64 × 25 partials
  __shared__ __align__(8) uint64_t bar;
  __shared__ float vmix[kOut], red[8];
  __shared__ unsigned tk;
  static_assert(kPass * kXs >= kChunks * kOut, "the finish's partials in xs");
  const int c = blockIdx.x, tid = threadIdx.x, MB = a.M;
  if (tid == 0) {
    mbar_init(&bar);
    const uint32_t wb = MODE == 2 ? kWBytesB : kWBytes;
    tma_load(W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, wb, &bar);
  } else if (tid == 32) {
    prefetch_l2(a.nw + c * 64);
    if (c == 0) prefetch_l2(a.sb);
    if (c == 1) prefetch_l2(a.sb + 26);
  } else if (is_post(MODE) && tid > 32 && tid < 64) {
    const int nc = (MB * 16 + 31) / 32, np = (MB * 4 + 31) / 32;
    for (int i = tid - 33; i < nc + np; i += 31) prefetch_l2(i < nc ? a.comb + i * 32 : a.post + (i - nc) * 32);
  } else if (tid >= 64) {
    for (int i = tid - 64; i < 4 * MB; i += kNT - 64) {
      const int m = i >> 2, j = i & 3;
      if constexpr (MODE == 2) {
        if (j == 0) prefetch_l2(a.in + (size_t)m * kHidden + c * kCh);
      } else {
        prefetch_l2(a.R + (size_t)m * kHcDim + j * kHidden + c * kCh);
      }
    }
  }
  griddep_wait();
  const int hl = (tid & 7) * 8, h0 = c * kCh + hl;
  for (int p0 = 0; p0 < MB; p0 += kPass) {
    const int mp = min(kPass, MB - p0);
    if (p0) __syncthreads();
    if (tid < 8 * mp) {
      float v[32];
      make_unit<MODE>(a, p0 + (tid >> 3), h0, v);
      store_unit<MODE>(xs[tid >> 3], hl, v);
    }
    __syncthreads();
    if (p0 == 0) mbar_wait(&bar, 0);
    chains<MODE, R>(W, xs, a, c, p0, mp);
  }
  __syncthreads();  // every chain's partials (and R') stored
  if (tid == 0) {   // release: bar.sync, then one thread's fence and acq_rel atomic (as k_pf's tickets)
    __threadfence();
    tk = atom_add_acq_rel(a.ep + a.wr0, 1u);
  }
  __syncthreads();
  griddep_launch();  // the next kernel's prologue under the finish
  const unsigned t = tk;
  const int idx = int(t & unsigned(kChunks - 1)), F = min(MB, kChunks);
  if (idx < kChunks - F) return;
  if (idx != kChunks - 1) {  // wait for the call's 64th arrival
    if (tid == 0) {
      const unsigned target = (t | unsigned(kChunks - 1)) + 1u;
      while (int(ld_acquire(a.ep + a.wr0) - target) < 0) __nanosleep(32);
    }
    __syncthreads();
  }
  Wts wt;
  load_wts(a, wt);
  float* part = &xs[0][0];
#pragma unroll 1
  for (int m = idx - (kChunks - F); m < MB; m += F) {
    row_finish<MODE>(a, m, wt, part, vmix, red);
    __syncthreads();  // part / vmix reused by the next row
  }
}

// ---- prefill post + pre (k_pf): 64 chunks × groups of kPfNB blocks of 16 rows, one launch (P072 / P106) -------------
struct PfSmem {
  uint8_t W[kWBytes];        // the chunk's fn, loaded once
  float xs[kPfRB][kCq];      // x_q of the block's rows (xsw order); in the finish: the norm weights (bf16)
  float vmix[kPfRB * kOut], pre_s[kPfRB * 4], red[4][2][8];
  uint64_t bar;
  unsigned ticket;
};
struct Unit {  // the inputs of one unit (row, 8 dims of the chunk): R's 4 streams, out, comb, post
  uint4 r[4], o;
  float4 cm[4], p;
};
__device__ __forceinline__ void unit_load(const Args& a, int m, int h0, Unit& d) {
  const bf16* r = a.R + (size_t)m * kHcDim;
#pragma unroll
  for (int j = 0; j < 4; j++) d.r[j] = *reinterpret_cast<const uint4*>(r + j * kHidden + h0);
  d.o = *reinterpret_cast<const uint4*>(a.in + (size_t)m * kHidden + h0);
#pragma unroll
  for (int i = 0; i < 4; i++) d.cm[i] = reinterpret_cast<const float4*>(a.comb + (size_t)m * 16)[i];
  d.p = *reinterpret_cast<const float4*>(a.post + (size_t)m * 4);
}
// make_unit's arithmetic on preloaded inputs (the same expressions)
template <int MODE>
__device__ __forceinline__ void unit_post(const Args& a, int m, int h0, const Unit& d, float (&v)[32]) {
  float cm[16], p[4], xi[4][8], o[8];
#pragma unroll
  for (int i = 0; i < 4; i++) cm[4 * i] = d.cm[i].x, cm[4 * i + 1] = d.cm[i].y, cm[4 * i + 2] = d.cm[i].z, cm[4 * i + 3] = d.cm[i].w;
  p[0] = d.p.x, p[1] = d.p.y, p[2] = d.p.z, p[3] = d.p.w;
#pragma unroll
  for (int j = 0; j < 4; j++) unpack8(d.r[j], xi[j]);
  unpack8(d.o, o);
  bf16* r = a.R + (size_t)m * kHcDim;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    uint32_t wv[4];
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
      const float v0 = post1(cm, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]);
      const float v1 = post1(cm, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]);
      wv[k / 2] = pack2(v0, v1);
      v[4 * k + j] = MODE == 3 ? lo16(wv[k / 2]) : v0;
      v[4 * (k + 1) + j] = MODE == 3 ? hi16(wv[k / 2]) : v1;
    }
    *reinterpret_cast<uint4*>(r + j * kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
  }
}

// the collapse of row mg by group g (64 threads: warps 2g, 2g + 1), thread t: the work of base threads
// e = 32·(2k + rw) + lane, k = 0..3 — the same 16 dims a thread, the same sequential Σol², the same warp butterflies
// (a base warp's lanes are this warp's lanes), the same butterfly over the 8 warp sums. nws: the norm weights (shared).
__device__ __forceinline__ void collapse4(const Args& a, int mg, const float (&pre)[4], float* red, int t, int g,
                                          const bf16* nws) {
  const int rw = t >> 5, l = t & 31;
  const bf16* r = a.R + (size_t)mg * kHcDim;
  float s[4];
  uint32_t pk[4][8];  // bf16(ol) of the 4 base threads' 16 dims
#pragma unroll
  for (int k2 = 0; k2 < 4; k2 += 2) {
    uint4 u[2][4][2];
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int e = 32 * (2 * (k2 + kk) + rw) + l;
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int c8 = 0; c8 < 2; c8++) u[kk][j][c8] = __ldcg(reinterpret_cast<const uint4*>(r + j * kHidden + e * 16 + c8 * 8));
    }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      float x[4][16];
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int c8 = 0; c8 < 2; c8++) unpack8(u[kk][j][c8], &x[j][c8 * 8]);
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float o0 = col1(pre, x[0][i], x[1][i], x[2][i], x[3][i]);
        s2 = __fmaf_rn(o0, o0, s2);
        const float o1 = col1(pre, x[0][i + 1], x[1][i + 1], x[2][i + 1], x[3][i + 1]);
        s2 = __fmaf_rn(o1, o1, s2);
        pk[k2 + kk][i / 2] = pack2(o0, o1);
      }
      s[k2 + kk] = s2;
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) s[k] = warp_sum(s[k]);  // base warp 2k + rw
  if (l == 0) {
#pragma unroll
    for (int k = 0; k < 4; k++) red[2 * k + rw] = s[k];
  }
  asm volatile("bar.sync %0, 64;\n" ::"r"(1 + g) : "memory");
  float v = l < 8 ? red[l] : 0.f;  // the base's warp 0 over the 8 warp sums
  v = warp_sum(v);
  const float rs = norm_rs(v);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int e = 32 * (2 * k + rw) + l;
    float w[16];
    unpack8(*reinterpret_cast<const uint4*>(nws + e * 16), w);
    unpack8(*reinterpret_cast<const uint4*>(nws + e * 16 + 8), w + 8);
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = pack2(norm_out(lo16(pk[k][i]), rs, w[2 * i]), norm_out(hi16(pk[k][i]), rs, w[2 * i + 1]));
    uint4* d = reinterpret_cast<uint4*>(a.inp + (size_t)mg * kHidden + e * 16);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

// the finish of row block b (this CTA arrived last at it): its rows' partials are in L2. Threads ≥ 256 (P651's ticket
// warp) only take the barriers. DISC (P652): a full block on aligned absolute rows (its partial lines its own) drops
// its partial lines from L2 once read (discard: no write-back of dead lines to DRAM).
template <int MODE, bool DISC>
__device__ __noinline__ void pf_finish(const Args& a, PfSmem& s, int b) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool w8 = tid < kPfNT;
  const int m0 = b * kPfRB, M = min(kPfRB, a.M - m0);
  bf16* nws = reinterpret_cast<bf16*>(&s.xs[0][0]);
  if (w8) {
    reinterpret_cast<uint4*>(nws)[tid] = reinterpret_cast<const uint4*>(a.nw)[tid];
    reinterpret_cast<uint4*>(nws)[tid + kPfNT] = reinterpret_cast<const uint4*>(a.nw)[tid + kPfNT];
    for (int i = tid; i < M * kOut; i += kPfNT) {  // y = P_0, y += P_c in chunk order; the 64 loads in flight
      const int m = i / kOut, n = i % kOut;
      const float* src = a.ws + ws_off(0, a.wr0 + m0 + m) + n;  // chunk k at + k · kWsReg
      float pv[kChunks];
#pragma unroll
      for (int k = 0; k < kChunks; k++) pv[k] = __ldcg(src + (size_t)k * kWsReg);
      float y = pv[0];
#pragma unroll
      for (int k = 1; k < kChunks; k++) y = __fadd_rn(y, pv[k]);
      s.vmix[i] = y;
    }
  }
  __syncthreads();
  if constexpr (DISC) {
    if (M == kPfRB && ((a.wr0 + m0) & (kPfRB - 1)) == 0) {
      const char* base = reinterpret_cast<const char*>(a.ws + ws_off(0, a.wr0 + m0));
      for (int l = tid; l < kChunks * (kWsReg * 4 / 128); l += blockDim.x)
        asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(base + (size_t)l * 128) : "memory");
    }
  }
  if (w8) {  // coefficients: warp w → rows 2w (lanes 0–15), 2w + 1 (lanes 16–31); pre for every row
    const int hb = lane & 16, m = 2 * warp + (hb >> 4);
    const float* vm = s.vmix + min(m, M - 1) * kOut;  // rows past the block compute a copy (all lanes shuffle)
    float po, cm;
    coeffs(vm, mix_factor<MODE>(vm[24]), a.sb, hb, po, cm);
    if (m < M) {
      if ((lane & 15) < 4) a.post[(size_t)(m0 + m) * 4 + (lane & 3)] = po;
      a.comb[(size_t)(m0 + m) * 16 + (lane & 15)] = cm;
    }
    if (tid < M * 4) {
      const float* v2 = s.vmix + (tid >> 2) * kOut;
      s.pre_s[tid] = pre_of(v2[tid & 3], mix_factor<MODE>(v2[24]), a.sb[24], a.sb[tid & 3]);
    }
  }
  __syncthreads();
  if (w8) {  // the collapse: group g (warps 2g, 2g + 1) → rows g, g + 4, g + 8, g + 12
    const int g = tid >> 6, t = tid & 63;
#pragma unroll 1
    for (int m = g, it = 0; m < M; m += 4, it++) {
      const float pr[4] = {s.pre_s[4 * m], s.pre_s[4 * m + 1], s.pre_s[4 * m + 2], s.pre_s[4 * m + 3]};
      collapse4(a, m0 + m, pr, s.red[g][it & 1], t, g, nws);
    }
  }
  if (tid == 0) a.cnt[a.wr0 + m0] = 0u;
  __syncthreads();  // xs / vmix / pre_s / red reused by the next finish
}

// grid (64 chunks, ⌈M / 32⌉ groups of 2 row blocks), 256 threads, programmatic launch. Warps 0–3 make x and R' (one
// unit a thread), then load the next block's inputs; warps 4–7 the chunk partials, a lane 4 rows' chains (one fn load
// for 4 rows); tid 128 takes the block's ticket; a block the CTA arrived last at is finished after the CTA's own blocks.
template <int MODE>
__global__ void __launch_bounds__(kPfNT, 2) k_pf(Args a) {
  __shared__ __align__(128) PfSmem s;
  const int c = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nblk = (a.M + kPfRB - 1) / kPfRB, b0 = blockIdx.y * kPfNB, b1 = min(b0 + kPfNB, nblk);
  if (tid == 0) {
    mbar_init(&s.bar);
    tma_load(s.W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * kWBytes, kWBytes, &s.bar);
  }
  griddep_wait();
  const int um = tid >> 3, hl = (tid & 7) * 8, h0 = c * kCh + hl;  // warps 0–3: unit (row um, dims h0 …)
  Unit d;
  if (tid < 128 && b0 * kPfRB + um < a.M) unit_load(a, b0 * kPfRB + um, h0, d);
  unsigned pend = 0;  // blocks (bit b − b0) to finish
#pragma unroll 1
  for (int b = b0; b < b1; b++) {
    const int m0 = b * kPfRB, M = min(kPfRB, a.M - m0);
    if (tid < 128 && um < M) {
      float v[32];
      unit_post<MODE>(a, m0 + um, h0, d, v);
#pragma unroll
      for (int k = 0; k < 8; k++)
        *reinterpret_cast<float4*>(&s.xs[um][xsw(4 * hl + 4 * k)]) = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    }
    __syncthreads();  // [A] xs ready
    if (tid < 128) {
      if (b + 1 < b1 && m0 + kPfRB + um < a.M) unit_load(a, m0 + kPfRB + um, h0, d);  // the next block in flight
    } else if (lane < kOut && 4 * (warp - 4) < M) {  // warp 4 + k → rows 4k … 4k + 3
      if (b == b0) mbar_wait(&s.bar, 0);
      const int n = lane < kMix ? lane : 0, r0 = 4 * (warp - 4);
      const bool ssl = lane >= kMix;
      const float* x0 = s.xs[r0];
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
      for (int q0 = 0; q0 < kCq; q0 += 8) {
        const float4 wa = fquad<false>(s.W, q0 >> 2, n), wb = fquad<false>(s.W, (q0 >> 2) + 1, n);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int rr = 0; rr < 4; rr++) {
          const float4 xa = *reinterpret_cast<const float4*>(x0 + rr * kCq + xsw(q0));
          const float4 xb = *reinterpret_cast<const float4*>(x0 + rr * kCq + xsw(q0 + 4));
          const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int k = 0; k < 8; k++) acc[rr] = __fmaf_rn(ssl ? xv[k] : wv[k], xv[k], acc[rr]);
        }
      }
#pragma unroll
      for (int rr = 0; rr < 4; rr++)
        if (r0 + rr < M) a.ws[ws_off(c, a.wr0 + m0 + r0 + rr) + lane] = acc[rr];
    }
    __syncthreads();  // [B] partials stored, xs free
    if (tid == 128) {  // release: bar.sync, then one thread's fence and acq_rel atomic
      __threadfence();
      s.ticket = atom_add_acq_rel(a.cnt + a.wr0 + m0, 1u);
    }
    __syncthreads();  // [C]
    if (s.ticket == kChunks - 1) pend |= 1u << (b - b0);
  }
  griddep_launch();
  if (!pend) return;
  __threadfence();
#pragma unroll 1
  for (int b = b0; b < b1; b++)
    if (pend >> (b - b0) & 1) pf_finish<MODE, false>(a, s, b);
}

// ---- P651 mhc_pf_tw: k_pf with the tickets off the block loop's path ------------------------------------------------
// k_pf's work and order per block (the same units, chains, partial stores and finish: bitwise k_pf) with NB blocks a
// CTA and a 9th warp taking the tickets: [A] / [B] are named barriers of warps 0–7; the consumers (warps 4–7) arrive
// at TK once their partials are stored, the ticket warp syncs TK, arrives at the next block's [A] (so TK's next
// arrivals come after this sync) and only then fences and takes the ticket — the block loop never waits on the
// fence / atomic round trip (k_pf's [B] → fence → atomic → [C] stall).
__device__ __forceinline__ void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
constexpr int kBarA = 1, kBarB = 2, kBarTK = 3;  // pf_finish's collapse4 uses 1 + g (g < 4) only after the loop

template <int MODE, int NB, bool DISC>
__global__ void __launch_bounds__(kNT, 2) k_pf2(Args a) {
  // MODE 3: post + pre (k_pf's units) · MODE 2: layer-0 pre (k_chunk<2>'s units: R = [e, e, e, e], x = e; the fp32
  // broadcast fn over the chunk's 64 dims) — k_rows<2>'s finish is pf_finish<2>'s (the collapse reads R' = e)
  static_assert(MODE == 3 || MODE == 2, "prefill post + pre or layer-0 pre");
  constexpr bool F32 = MODE == 2;
  constexpr int NQ = F32 ? kCh : kCq;  // x_q a row a chunk
  __shared__ __align__(128) PfSmem s;
  const int c = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nblk = (a.M + kPfRB - 1) / kPfRB, b0 = blockIdx.y * NB, b1 = min(b0 + NB, nblk);
  if (tid == 0) {
    constexpr uint32_t wb = F32 ? kWBytesB : kWBytes;
    mbar_init(&s.bar);
    tma_load(s.W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, wb, &s.bar);
  }
  griddep_wait();
  if (warp == 8) {  // the ticket warp
    unsigned pend = 0;
    nb_arrive(kBarA, kNT);
#pragma unroll 1
    for (int b = b0; b < b1; b++) {
      nb_sync(kBarTK, 160);
      if (b + 1 < b1) nb_arrive(kBarA, kNT);
      if (lane == 0) {
        __threadfence();
        if (atom_add_acq_rel(a.cnt + a.wr0 + b * kPfRB, 1u) == kChunks - 1) pend |= 1u << (b - b0);
      }
    }
    if (lane == 0) s.ticket = pend;
  } else {
    const int um = tid >> 3, hl = (tid & 7) * 8, h0 = c * kCh + hl;  // warps 0–3: unit (row um, dims h0 …)
    Unit d;
    uint4 e = {};
    auto load = [&](int m) {
      if constexpr (F32) e = *reinterpret_cast<const uint4*>(a.in + (size_t)m * kHidden + h0);
      else unit_load(a, m, h0, d);
    };
    if (tid < 128 && b0 * kPfRB + um < a.M) load(b0 * kPfRB + um);
#pragma unroll 1
    for (int b = b0; b < b1; b++) {
      const int m0 = b * kPfRB, M = min(kPfRB, a.M - m0);
      if (tid < 128 && um < M) {
        if constexpr (F32) {  // make_unit<2>: R = [e, e, e, e], x = e
          bf16* r = a.R + (size_t)(m0 + um) * kHcDim;
#pragma unroll
          for (int j = 0; j < 4; j++) *reinterpret_cast<uint4*>(r + j * kHidden + h0) = e;
          float v[8];
          unpack8(e, v);
          *reinterpret_cast<float4*>(&s.xs[um][hl]) = make_float4(v[0], v[1], v[2], v[3]);
          *reinterpret_cast<float4*>(&s.xs[um][hl + 4]) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
          float v[32];
          unit_post<MODE>(a, m0 + um, h0, d, v);
#pragma unroll
          for (int k = 0; k < 8; k++)
            *reinterpret_cast<float4*>(&s.xs[um][xsw(4 * hl + 4 * k)]) = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
        }
      }
      nb_sync(kBarA, kNT);  // [A] xs ready (and the ticket warp done with the previous block's TK)
      if (tid < 128) {
        if (b + 1 < b1 && m0 + kPfRB + um < a.M) load(m0 + kPfRB + um);  // the next block in flight
      } else {
        if (lane < kOut && 4 * (warp - 4) < M) {  // warp 4 + k → rows 4k … 4k + 3
          if (b == b0) mbar_wait(&s.bar, 0);
          const int n = lane < kMix ? lane : 0, r0 = 4 * (warp - 4);
          const bool ssl = lane >= kMix;
          const float* x0 = s.xs[r0];
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
          for (int q0 = 0; q0 < NQ; q0 += 8) {
            const float4 wa = fquad<F32>(s.W, q0 >> 2, n), wb = fquad<F32>(s.W, (q0 >> 2) + 1, n);
            const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int rr = 0; rr < 4; rr++) {
              const float4 xa = *reinterpret_cast<const float4*>(x0 + rr * kCq + (F32 ? q0 : xsw(q0)));
              const float4 xb = *reinterpret_cast<const float4*>(x0 + rr * kCq + (F32 ? q0 + 4 : xsw(q0 + 4)));
              const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
              for (int k = 0; k < 8; k++) acc[rr] = __fmaf_rn(ssl ? xv[k] : wv[k], xv[k], acc[rr]);
            }
          }
#pragma unroll
          for (int rr = 0; rr < 4; rr++)
            if (r0 + rr < M) a.ws[ws_off(c, a.wr0 + m0 + r0 + rr) + lane] = acc[rr];
        }
        nb_arrive(kBarTK, 160);  // this block's partials stored (for the ticket warp)
      }
      nb_sync(kBarB, kPfNT);  // [B] xs free
    }
  }
  __syncthreads();
  const unsigned pend = s.ticket;
  griddep_launch();
  if (!pend) return;
  __threadfence();
#pragma unroll 1
  for (int b = b0; b < b1; b++)
    if (pend >> (b - b0) & 1) pf_finish<MODE, DISC>(a, s, b);
}

// ---- head: the last post + hc_contract (+ model.norm): one CTA (256 threads) a row ------------------------------------
__global__ void __launch_bounds__(256) k_head(const bf16* __restrict__ out, const bf16* R, const float* __restrict__ post,
                                              const float* __restrict__ comb, bf16* Rout, const bf16* __restrict__ nw,
                                              bf16* h) {
  __shared__ float red[8];
  const int m = blockIdx.x, tid = threadIdx.x;
  griddep_wait();  // post / comb / R / out come from earlier kernels
  float c[16], p[4];
#pragma unroll
  for (int i = 0; i < 16; i++) c[i] = comb[(size_t)m * 16 + i];
#pragma unroll
  for (int i = 0; i < 4; i++) p[i] = post[(size_t)m * 4 + i];
  float hv[16];
#pragma unroll
  for (int c8 = 0; c8 < 2; c8++) {
    const int h0 = tid * 16 + c8 * 8;
    float xi[4][8], o[8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(R + (size_t)m * kHcDim + j * kHidden + h0), xi[j]);
    unpack8(*reinterpret_cast<const uint4*>(out + (size_t)m * kHidden + h0), o);
    float rb[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t wv[4];
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        wv[k / 2] = pack2(post1(c, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]),
                          post1(c, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]));
        rb[j][k] = lo16(wv[k / 2]), rb[j][k + 1] = hi16(wv[k / 2]);
      }
      if (Rout) *reinterpret_cast<uint4*>(Rout + (size_t)m * kHcDim + j * kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    }
#pragma unroll
    for (int k = 0; k < 8; k++)
      hv[c8 * 8 + k] = rbf(__fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(rb[0][k], rb[1][k]), rb[2][k]), rb[3][k]), 0.25f));
  }
  griddep_launch();
  uint32_t o[8];
  if (nw) {
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) s2 = __fmaf_rn(hv[i], hv[i], s2);
    const float rs = norm_rs(block_sum256<false>(s2, red));
    float w[16];
    unpack8(*reinterpret_cast<const uint4*>(nw + tid * 16), w);
    unpack8(*reinterpret_cast<const uint4*>(nw + tid * 16 + 8), w + 8);
#pragma unroll
    for (int i = 0; i < 8; i++)
      o[i] = pack2(__fmul_rn(rbf(__fmul_rn(hv[2 * i], rs)), w[2 * i]), __fmul_rn(rbf(__fmul_rn(hv[2 * i + 1], rs)), w[2 * i + 1]));
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = pack2(hv[2 * i], hv[2 * i + 1]);
  }
  uint4* d = reinterpret_cast<uint4*>(h + (size_t)m * kHidden + tid * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// ---- host ---------------------------------------------------------------------------------------------------------------
template <class... P, class... A>
void launch_pdl(void (*k)(P...), dim3 grid, int threads, size_t smem, cudaStream_t s, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

// rows a warp chain (ERNIE P164's measured choice): the 8 warps cover ⌈rows a pass / R⌉
int rows_of(int M) {
  const int mp = M < kPass ? M : kPass;
  return M == 1 ? 1 : mp <= 8 ? 2 : 4;
}

template <int MODE>
void chunk_rows(const Args& a, int rb, cudaStream_t s) {
  const dim3 g(kChunks, (a.M + rb - 1) / rb);
  switch (rows_of(a.M < rb ? a.M : rb)) {
    case 1: launch_pdl(k_chunk<MODE, 1>, g, kNT, 0, s, a, rb); break;
    case 2: launch_pdl(k_chunk<MODE, 2>, g, kNT, 0, s, a, rb); break;
    default: launch_pdl(k_chunk<MODE, 4>, g, kNT, 0, s, a, rb); break;
  }
  launch_pdl(k_rows<MODE>, dim3(a.M), kNT, 0, s, a);
}
template <int MODE>
void dec1(const Args& a, cudaStream_t s) {  // P650: M ≤ kDecRB, one launch
  switch (rows_of(a.M)) {
    case 1: launch_pdl(k_dec1<MODE, 1>, dim3(kChunks), kNT, 0, s, a); break;
    case 2: launch_pdl(k_dec1<MODE, 2>, dim3(kChunks), kNT, 0, s, a); break;
    default: launch_pdl(k_dec1<MODE, 4>, dim3(kChunks), kNT, 0, s, a); break;
  }
}

// rows [r0, r0 + M) of buffers whose row 0 the pointers are at (in: [·][4096], R: [·][16384], post / comb, inp)
template <int MODE>
void run(const MhcW& m, const bf16* in, bf16* R, int r0, int M, float* post, float* comb, bf16* inp, Kind k,
         cudaStream_t s) {
  if (M <= 0) return;
  if (r0 < 0 || !g_ws || r0 + M > g_rows)
    qlog::fail("mhc", "rows %d … %d beyond the %d reserved (mhc::reserve at load)", r0, r0 + M - 1, g_rows);
  const void* w = MODE == 2 ? static_cast<const void*>(m.fnb) : static_cast<const void*>(m.fnq);
  if (!w) qlog::fail("mhc", MODE == 2 ? "layer-0 pre on a mixer without fnb" : "mixer not uploaded");
  const size_t o = size_t(r0);
  const Args a{w,          m.sb,          m.nw,  R ? R + o * kHcDim : nullptr, in ? in + o * kHidden : nullptr,
               post + o * 4, comb + o * 16, inp + o * kHidden, g_ws, g_cnt, g_ep, M, r0};
  if (g_base) {
    k_base<MODE><<<M, 256, size_t(MODE == 2 ? kHidden : kHcDim) * 4, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if constexpr (MODE == 3 || MODE == 2) {
    if ((MODE == 3 || k == Kind::prefill) && patch::on(patch::mhc_pf_tw)) {
      const int nb = g_pf_nb, gy = (M + kPfRB * nb - 1) / (kPfRB * nb);
      const bool disc = patch::on(patch::mhc_pf_discard);
      auto k2 = nb == 4 ? (disc ? k_pf2<MODE, 4, true> : k_pf2<MODE, 4, false>)
                        : (disc ? k_pf2<MODE, 2, true> : k_pf2<MODE, 2, false>);
      launch_pdl(k2, dim3(kChunks, gy), kNT, 0, s, a);
      return;
    }
  }
  if constexpr (MODE == 3) {
    launch_pdl(k_pf<3>, dim3(kChunks, (M + kPfRB * kPfNB - 1) / (kPfRB * kPfNB)), kPfNT, 0, s, a);
  } else {
    if (k == Kind::dec && M <= kDecRB && g_dec1_ok && patch::on(patch::mhc_dec1)) dec1<MODE>(a, s);
    else chunk_rows<MODE>(a, k == Kind::prefill ? kPfRB : kDecRB, s);
  }
}

uint16_t bf16_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
template <class T>
T* upload_vec(const std::vector<T>& v) {
  T* d;
  CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
float bf2f(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

MhcW upload_host(const uint16_t* fn, const float* base, const float* scale, const void* norm, bool norm_f32,
                 bool broadcast) {
  MhcW m;
  std::vector<uint16_t> q(size_t(kHcDim) * kMix);  // [h][n][j]: quad Q = h (q = 4h + j)
  for (int n = 0; n < kMix; n++)
    for (int j = 0; j < kStreams; j++)
      for (int h = 0; h < kHidden; h++) q[(size_t(h) * kMix + n) * 4 + j] = fn[size_t(n) * kHcDim + size_t(j) * kHidden + h];
  m.fnq = upload_vec(q);
  if (broadcast) {  // Σ_j fn[n][j·H + h], j in order (fp32), [h/4][n][h%4]
    std::vector<float> b(size_t(kHidden) * kMix);
    for (int n = 0; n < kMix; n++)
      for (int h = 0; h < kHidden; h++) {
        float s = bf2f(fn[size_t(n) * kHcDim + h]);
        for (int j = 1; j < kStreams; j++) s += bf2f(fn[size_t(n) * kHcDim + size_t(j) * kHidden + h]);
        b[(size_t(h / 4) * kMix + n) * 4 + h % 4] = s;
      }
    m.fnb = upload_vec(b);
  }
  std::vector<float> sb(27);
  std::memcpy(sb.data(), base, kMix * 4);
  std::memcpy(sb.data() + kMix, scale, 3 * 4);
  m.sb = upload_vec(sb);
  std::vector<uint16_t> nw(kHidden);
  for (int i = 0; i < kHidden; i++)
    nw[i] = norm_f32 ? bf16_rn(static_cast<const float*>(norm)[i]) : static_cast<const uint16_t*>(norm)[i];
  m.nw = reinterpret_cast<bf16*>(upload_vec(nw));
  return m;
}

MhcW upload(const Weights& W, const std::string& prefix, bool ffn, bool broadcast) {
  const std::string p = prefix + (ffn ? "hc_ffn_" : "hc_attn_");
  const std::string nn = prefix + (ffn ? "post_attention_layernorm.weight" : "input_layernorm.weight");
  auto need = [&](const std::string& n, const char* dt, size_t bytes) {
    const auto& t = W.info(n);
    if (t.dtype != dt || W.local_bytes(n) != bytes) qlog::fail("mhc", "%s: %s, %llu bytes (want %s, %zu)", n.c_str(),
                                                               t.dtype.c_str(), (unsigned long long)W.local_bytes(n), dt, bytes);
  };
  need(p + "fn", "BF16", size_t(kMix) * kHcDim * 2);
  need(p + "base", "F32", kMix * 4);
  need(p + "scale", "F32", 3 * 4);
  const bool nf32 = W.info(nn).dtype == "F32";
  need(nn, nf32 ? "F32" : "BF16", size_t(kHidden) * (nf32 ? 4 : 2));
  const auto fn = W.slice(p + "fn"), base = W.slice(p + "base"), scale = W.slice(p + "scale"), nw = W.slice(nn);
  return upload_host(reinterpret_cast<const uint16_t*>(fn.data()), reinterpret_cast<const float*>(base.data()),
                     reinterpret_cast<const float*>(scale.data()), nw.data(), nf32, broadcast);
}

void release(MhcW& m) {
  cudaFree(m.fnq), cudaFree(m.fnb), cudaFree(m.sb), cudaFree(m.nw);
  m = MhcW{};
}

void reserve(int max_rows) {
  if (max_rows <= g_rows) return;
  if (g_ws) cudaFree(g_ws), cudaFree(g_cnt), cudaFree(g_ep);
  CUDA_CHECK(cudaMalloc(&g_ws, ws_floats(max_rows) * 4));
  CUDA_CHECK(cudaMalloc(&g_cnt, size_t(max_rows) * sizeof(unsigned)));
  CUDA_CHECK(cudaMemset(g_cnt, 0, size_t(max_rows) * sizeof(unsigned)));
  CUDA_CHECK(cudaMalloc(&g_ep, size_t(max_rows) * sizeof(unsigned)));
  CUDA_CHECK(cudaMemset(g_ep, 0, size_t(max_rows) * sizeof(unsigned)));
  g_rows = max_rows;
  if (const char* e = std::getenv("G53_MHC_PF_NB")) pf_blocks(std::atoi(e));
  static const bool attrs = [] {  // shared-memory opt-ins, once (not inside a graph capture)
    CUDA_CHECK(cudaFuncSetAttribute(k_base<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHcDim * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_base<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHcDim * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_base<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHcDim * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_base<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kHidden * 4));
    // P650's waiting finishers need its 64 CTAs resident at once with room to spare: else the two launches
    int dev = 0, sms = 0, per = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    for (auto k : {k_dec1<0, 1>, k_dec1<0, 2>, k_dec1<0, 4>, k_dec1<1, 1>, k_dec1<1, 2>, k_dec1<1, 4>, k_dec1<2, 1>,
                   k_dec1<2, 2>, k_dec1<2, 4>}) {
      int b = 0;
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, kNT, 0));
      per = per ? std::min(per, b) : b;
    }
    g_dec1_ok = per * sms >= kChunks + kChunks / 4;
    if (!g_dec1_ok) qlog::warn("mhc", "P650 off: %d k_dec1 CTAs resident (%d SMs × %d) < %d", per * sms, sms, per,
                               kChunks + kChunks / 4);
    return true;
  }();
  (void)attrs;
}

void pre_embed(const MhcW& m, const bf16* e, bf16* R, int M, float* post, float* comb, bf16* inp, Kind k,
               cudaStream_t s) {
  run<2>(m, e, R, 0, M, post, comb, inp, k, s);
}
void post_pre(const MhcW& m, const bf16* out, bf16* R, int M, float* post, float* comb, bf16* inp, Kind k,
              cudaStream_t s) {
  if (k == Kind::prefill) run<3>(m, out, R, 0, M, post, comb, inp, k, s);
  else run<1>(m, out, R, 0, M, post, comb, inp, k, s);
}
void pre(const MhcW& m, const bf16* R, int M, float* post, float* comb, bf16* inp, Kind k, cudaStream_t s) {
  run<0>(m, nullptr, const_cast<bf16*>(R), 0, M, post, comb, inp, k, s);
}
void head(const bf16* out, const bf16* R, const float* post, const float* comb, int M, bf16* Rout, const bf16* norm_w,
          bf16* h, cudaStream_t s) {
  if (M <= 0) return;
  launch_pdl(k_head, dim3(M), 256, 0, s, out, R, post, comb, Rout, norm_w, h);
}

void post_pre_rows(const MhcW& m, const Step& st, int r0, int n, Kind k, cudaStream_t s) {
  if (k == Kind::prefill) run<3>(m, st.out, st.R, r0, n, st.post, st.comb, st.inp, k, s);
  else run<1>(m, st.out, st.R, r0, n, st.post, st.comb, st.inp, k, s);
}
void pre_embed_rows(const MhcW& m, const Step& st, int r0, int n, Kind k, cudaStream_t s) {
  run<2>(m, st.out, st.R, r0, n, st.post, st.comb, st.inp, k, s);
}
void head_rows(const Step& st, int r0, int n, bf16* Rout, const bf16* norm_w, bf16* h, cudaStream_t s) {
  if (n <= 0) return;
  const size_t o = size_t(r0);
  launch_pdl(k_head, dim3(n), 256, 0, s, st.out + o * kHidden, st.R + o * kHcDim, st.post + o * 4, st.comb + o * 16,
             Rout ? Rout + o * kHcDim : nullptr, norm_w, h + o * kHidden);
}

void force_base(bool on) { g_base = on; }
float* workspace() { return g_ws; }
size_t workspace_bytes() { return ws_floats(g_rows) * 4; }
void pf_blocks(int nb) { g_pf_nb = nb == 2 ? 2 : 4; }

}  // namespace glm53f::mhc
