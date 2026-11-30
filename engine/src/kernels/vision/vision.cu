// vision.cu — GLM-5.3-Flash vision tower kernels (vision.h has the math and the contracts).
//
// Day-1 checklist (docs/ladder.md):
//   Family: vision tower (ViT 24 blocks + merger)  Formats: W4A16 NVFP4 (mlp, merger), bf16 (patch embed, downsample);
//   MXFP8 W8A8 attention projections on kernels/gemm  Regimes: prefill only (an image / a video group is one call)
//   - One entry per op, M any; a row's bits never depend on M or the tile (one MMA chain over k a value).       ✓
//   - Floor: tools/floor.py-style FLOPs (90 TFLOPS bf16, 180 fp8) printed by tests/test_vision.py.              ✓
//   - Bits: deterministic, batch-invariant (rows alone == batched; a sequence's attention only its own rows).   ✓
//   - v1: 128 × 128 GEMM tiles, 4 / 3-stage cp.async, the weight fragments pre-packed per lane (no ldmatrix for
//     weights, the NVFP4 dequant in registers); FlashAttention-2 forward (64 query rows a CTA, 64-key tiles,
//     double-buffered K / V). No PDL, no graph (an encode is a few hundred launches on one stream).
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/log.h"
#include "kernels/vision/vision.h"

namespace glm53f::vis {
namespace {

// ---- PTX helpers ----------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
// d += a · b, m16n8k16 bf16, fp32 accumulate
__device__ __forceinline__ void mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Two e2m1 codes (low nibble = lower k) → bf16x2 of value · 2^-126: the code's exponent bits into the low two of bf16's
// exponent, its mantissa bit into the top mantissa bit (e = 0 lands on bf16's subnormal 0.5 · 2^-126 — the same factor).
__device__ __forceinline__ uint32_t e2m1x2(uint32_t c) {
  return ((c & 0x7u) << 6) | ((c & 0x8u) << 12) | ((c & 0x70u) << 18) | ((c & 0x80u) << 24);
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// ---- the GEMM -------------------------------------------------------------------------------------------------------
constexpr int BM = 128, BN = 128, BK = 64, kThreads = 256;
constexpr int kXStage = BM * BK * 2;                     // 16 KB activations a stage
template <int FMT> struct WS;
template <> struct WS<kWNvfp4> { static constexpr int codes = 16 * 256, scales = 16 * 64, stages = 4; };
template <> struct WS<kWBf16> { static constexpr int codes = 16 * 1024, scales = 0, stages = 3; };
template <int FMT> constexpr int stage_bytes() { return kXStage + WS<FMT>::codes + WS<FMT>::scales; }
template <int FMT> constexpr int smem_bytes() { return WS<FMT>::stages * stage_bytes<FMT>(); }

struct GArgs {
  const bf16* x;
  long ldx;
  int M, N, K;
  const uint8_t* w;
  const uint8_t* s;
  const float* alpha;
  const float* bias;
  bf16* y;
  long ldy;
};

template <int FMT>
__device__ __forceinline__ void g_load(const GArgs& a, uint8_t* st, int m0, int n0, int kb, int tid) {
  uint8_t* xs = st;
  const int KB = a.K / BK;
#pragma unroll
  for (int i = 0; i < 4; i++) {  // activations: 128 rows × 8 chunks of 16 B, chunk swizzled by row & 7
    const int c = tid + i * kThreads, r = c >> 3, ch = c & 7, m = m0 + r;
    const bool ok = m < a.M;
    const bf16* src = a.x + (ok ? size_t(m) * a.ldx + size_t(kb) * BK + ch * 8 : 0);
    cp16(xs + r * 128 + ((ch ^ (r & 7)) << 4), src, ok);
  }
  uint8_t* ws = st + kXStage;
  const int T0 = n0 / 8;
  if constexpr (FMT == kWNvfp4) {
    {  // codes: 16 tiles × 256 B
      const int tl = tid >> 4, part = tid & 15;
      cp16(ws + tl * 256 + part * 16, a.w + (size_t(T0 + tl) * KB + kb) * 256 + part * 16, true);
    }
    if (tid < 64) {  // scales: 16 tiles × 64 B
      const int tl = tid >> 2, part = tid & 3;
      cp16(ws + WS<kWNvfp4>::codes + tl * 64 + part * 16, a.s + (size_t(T0 + tl) * KB + kb) * 64 + part * 16, true);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) {  // 16 tiles × 1024 B
      const int c = tid + i * kThreads, tl = c >> 6, part = c & 63;
      cp16(ws + tl * 1024 + part * 16, a.w + (size_t(T0 + tl) * KB + kb) * 1024 + part * 16, true);
    }
  }
}

template <int FMT, int EPI>
__global__ void __launch_bounds__(kThreads, 1) k_gemm(GArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp & 1, wn = warp >> 1;  // 2 × 64 tokens, 4 × 32 features
  const int g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int KB = a.K / BK;
  constexpr int S = WS<FMT>::stages, SB = stage_bytes<FMT>();
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
  for (int p = 0; p < S - 1; p++) {
    if (p < KB) g_load<FMT>(a, sm + p * SB, m0, n0, p, tid);
    cp_commit();
  }
  for (int kb = 0; kb < KB; kb++) {
    cp_wait<S - 2>();
    __syncthreads();
    {
      const int nk = kb + S - 1;
      if (nk < KB) g_load<FMT>(a, sm + (nk % S) * SB, m0, n0, nk, tid);
      cp_commit();
    }
    const uint8_t* xs = sm + (kb % S) * SB;
    const uint8_t* ws = xs + kXStage;
    uint2 cw[4], sw[4];
    if constexpr (FMT == kWNvfp4) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int tl = wn * 4 + j;
        cw[j] = *reinterpret_cast<const uint2*>(ws + tl * 256 + lane * 8);
        sw[j] = *reinterpret_cast<const uint2*>(ws + WS<kWNvfp4>::codes + tl * 64 + g * 8);
      }
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint32_t af[4][4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = wm * 64 + i * 16 + (lane & 15), ch = s * 2 + (lane >> 4);
        ldsm4(af[i], xs + r * 128 + ((ch ^ (r & 7)) << 4));
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t b0, b1;
        if constexpr (FMT == kWNvfp4) {
          const uint32_t word = s < 2 ? cw[j].x : cw[j].y;
          const uint32_t two = (word >> ((s & 1) * 16)) & 0xffffu;  // bytes 2s, 2s + 1
          const uint32_t sc16 = ((s < 2 ? sw[j].x : sw[j].y) >> ((s & 1) * 16)) & 0xffffu;
          const uint32_t sc = sc16 | (sc16 << 16);
          b0 = hmul2(e2m1x2(two & 0xffu), sc);
          b1 = hmul2(e2m1x2(two >> 8), sc);
        } else {
          const uint2 v = *reinterpret_cast<const uint2*>(ws + (wn * 4 + j) * 1024 + s * 256 + lane * 8);
          b0 = v.x, b1 = v.y;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) mma(acc[i][j], af[i], b0, b1);
      }
    }
  }
  cp_wait<0>();
  // epilogue: v = acc · α + b per packed feature
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int f = n0 + wn * 32 + j * 8 + 2 * t;
    const float al0 = a.alpha[f], al1 = a.alpha[f + 1], bi0 = a.bias[f], bi1 = a.bias[f + 1];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      acc[i][j][0] = fmaf(acc[i][j][0], al0, bi0), acc[i][j][1] = fmaf(acc[i][j][1], al1, bi1);
      acc[i][j][2] = fmaf(acc[i][j][2], al0, bi0), acc[i][j][3] = fmaf(acc[i][j][3], al1, bi1);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int m = m0 + wm * 64 + i * 16 + g + h * 8;
      if (m >= a.M) continue;
      bf16* yr = a.y + size_t(m) * a.ldy;
      if constexpr (EPI == kEpiBf16) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int f = n0 + wn * 32 + j * 8 + 2 * t;
          *reinterpret_cast<uint32_t*>(yr + f) = pack_bf2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        }
      } else {
#pragma unroll
        for (int p = 0; p < 2; p++) {  // tiles 2p (gate) and 2p + 1 (up) hold the same features
          const int tg = (n0 + wn * 32) / 8 + 2 * p;
          const int f = (tg / 2) * 8 + 2 * t;
          float o[2];
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const float gv = fminf(bf16r(acc[i][2 * p][2 * h + e]), kSwiglu);
            const float uv = fminf(fmaxf(bf16r(acc[i][2 * p + 1][2 * h + e]), -kSwiglu), kSwiglu);
            o[e] = bf16r(gv / (1.f + expf(-gv))) * uv;
          }
          *reinterpret_cast<uint32_t*>(yr + f) = pack_bf2(o[0], o[1]);
        }
      }
    }
  }
}

// ---- attention ------------------------------------------------------------------------------------------------------
constexpr int AQ = 64, AK = 64, kAThreads = 128, kQkv = 3 * kDim;
constexpr float kScaleLog2 = 0.125f * 1.4426950408889634f;  // 64^-½ · log2(e)

__device__ __forceinline__ void a_load_kv(uint8_t* ks, uint8_t* vs, const bf16* qkv, int start, int len, int k0,
                                          int h, int tid) {
#pragma unroll
  for (int i = 0; i < 4; i++) {  // K and V: 64 rows × 8 chunks each
    const int c = tid + i * kAThreads, r = c >> 3, ch = c & 7, key = k0 + r;
    const bool ok = key < len;
    const bf16* src = qkv + (ok ? size_t(start + key) * kQkv + h * kHeadDim + ch * 8 : 0);
    const int off = r * 128 + ((ch ^ (r & 7)) << 4);
    cp16(ks + off, src + (ok ? kDim : 0), ok);
    cp16(vs + off, src + (ok ? 2 * kDim : 0), ok);
  }
}

__global__ void __launch_bounds__(kAThreads) k_attn(const bf16* __restrict__ qkv, bf16* __restrict__ o,
                                                    const int4* __restrict__ tiles) {
  __shared__ __align__(128) uint8_t qs[AQ * 128];
  __shared__ __align__(128) uint8_t kvs[2][2][AK * 128];
  const int4 tl = tiles[blockIdx.x];
  const int start = tl.x, len = tl.y, q0 = tl.z, h = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c = tid + i * kAThreads, r = c >> 3, ch = c & 7, q = q0 + r;
    const bool ok = q < len;
    cp16(qs + r * 128 + ((ch ^ (r & 7)) << 4), qkv + (ok ? size_t(start + q) * kQkv + h * kHeadDim + ch * 8 : 0), ok);
  }
  a_load_kv(kvs[0][0], kvs[0][1], qkv, start, len, 0, h, tid);
  cp_commit();
  const int nkt = (len + AK - 1) / AK;
  uint32_t qf[4][4];
  float oacc[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  for (int kt = 0; kt < nkt; kt++) {
    if (kt + 1 < nkt) a_load_kv(kvs[(kt + 1) & 1][0], kvs[(kt + 1) & 1][1], qkv, start, len, (kt + 1) * AK, h, tid);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (kt == 0) {
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const int r = warp * 16 + (lane & 15), ch = s * 2 + (lane >> 4);
        ldsm4(qf[s], qs + r * 128 + ((ch ^ (r & 7)) << 4));
      }
    }
    const uint8_t* ks = kvs[kt & 1][0];
    const uint8_t* vs = kvs[kt & 1][1];
    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) sacc[j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {  // key tiles 2jj, 2jj + 1
        uint32_t b[4];
        const int mi = lane >> 3, r = (2 * jj + (mi >> 1)) * 8 + (lane & 7), ch = 2 * s + (mi & 1);
        ldsm4(b, ks + r * 128 + ((ch ^ (r & 7)) << 4));
        mma(sacc[2 * jj], qf[s], b[0], b[1]);
        mma(sacc[2 * jj + 1], qf[s], b[2], b[3]);
      }
    }
    // mask keys past the sequence, online softmax (rows g, g + 8 of this warp's 16)
    const int kbase = kt * AK;
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = kbase + j * 8 + 2 * t + (e & 1);
        float v = key < len ? sacc[j][e] * kScaleLog2 : -INFINITY;
        sacc[j][e] = v;
        mx[e >> 1] = fmaxf(mx[e >> 1], v);
      }
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      const float mn = fmaxf(mrow[r], mx[r]);
      corr[r] = mrow[r] == -INFINITY ? 0.f : ex2(mrow[r] - mn);
      mrow[r] = mn;
      lrow[r] *= corr[r];
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      oacc[j][0] *= corr[0], oacc[j][1] *= corr[0], oacc[j][2] *= corr[1], oacc[j][3] *= corr[1];
    }
    uint32_t pf[4][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float p[4];
#pragma unroll
      for (int e = 0; e < 4; e++) p[e] = ex2(sacc[j][e] - mrow[e >> 1]);
      lrow[0] += p[0] + p[1], lrow[1] += p[2] + p[3];  // fp32 P sums (FlashAttention-2), bf16 P for the PV MMA
      pf[j >> 1][(j & 1) * 2 + 0] = pack_bf2(p[0], p[1]);
      pf[j >> 1][(j & 1) * 2 + 1] = pack_bf2(p[2], p[3]);
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {  // keys 16u … 16u + 15
      const uint32_t a4[4] = {pf[u][0], pf[u][1], pf[u][2], pf[u][3]};
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {  // dim tiles 2jj, 2jj + 1
        uint32_t b[4];
        const int mi = lane >> 3, r = u * 16 + (mi & 1) * 8 + (lane & 7), ch = 2 * jj + (mi >> 1);
        ldsm4t(b, vs + r * 128 + ((ch ^ (r & 7)) << 4));
        mma(oacc[2 * jj], a4, b[0], b[1]);
        mma(oacc[2 * jj + 1], a4, b[2], b[3]);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int q = q0 + warp * 16 + g + r * 8;
    if (q >= len) continue;
    const float inv = 1.f / lrow[r];
    bf16* orow = o + size_t(start + q) * kDim + h * kHeadDim;
#pragma unroll
    for (int j = 0; j < 8; j++)
      *reinterpret_cast<uint32_t*>(orow + j * 8 + 2 * t) = pack_bf2(oacc[j][2 * r] * inv, oacc[j][2 * r + 1] * inv);
  }
}

// ---- small ops ------------------------------------------------------------------------------------------------------
__global__ void k_rope_table(bf16* cos, bf16* sin) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kRopeMax * 16) return;
  const int p = i >> 4, j = i & 15;
  const float inv = __fdiv_rn(1.f, powf(10000.f, __fdiv_rn(float(2 * j), 32.f)));
  const float f = __fmul_rn(float(p), inv);
  cos[i] = __float2bfloat16_rn(cosf(f));
  sin[i] = __float2bfloat16_rn(sinf(f));
}

// one warp per (row, q or k head): lane l holds dims l and l + 32 (the NeoX pair)
__global__ void k_qk_rope(bf16* qkv, int P, const bf16* __restrict__ qw, const bf16* __restrict__ kw,
                          const short2* __restrict__ pos, const bf16* __restrict__ cos, const bf16* __restrict__ sin) {
  const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (wid >= P * 2 * kHeads) return;
  const int row = wid / (2 * kHeads), hh = wid % (2 * kHeads);  // hh < 16: q head, else k head
  bf16* x = qkv + size_t(row) * kQkv + (hh < kHeads ? 0 : kDim) + (hh % kHeads) * kHeadDim;
  const bf16* w = hh < kHeads ? qw : kw;
  const float x0 = __bfloat162float(x[lane]), x1 = __bfloat162float(x[lane + 32]);
  float ss = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(ss / 64.f + 1e-5f);
  const float y0 = x0 * (rs * __bfloat162float(w[lane])), y1 = x1 * (rs * __bfloat162float(w[lane + 32]));
  const short2 ps = pos[row];
  const int p = lane < 16 ? ps.x : ps.y, j = lane & 15;
  const float c = __bfloat162float(cos[p * 16 + j]), s = __bfloat162float(sin[p * 16 + j]);
  x[lane] = __float2bfloat16_rn(y0 * c - y1 * s);
  x[lane + 32] = __float2bfloat16_rn(y1 * c + y0 * s);
}

// one warp per row of 1024: chunks of 8 at lane, lane + 32, … (4 a lane)
__global__ void k_add_rms(const bf16* __restrict__ x, bf16* r, const bf16* __restrict__ w, float eps, bf16* y, int P) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= P) return;
  float v[4][8];
  float ss = 0.f;
  bf16* rr = r + size_t(row) * kDim;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const int off = (lane + c * 32) * 8;
    uint4 ru = *reinterpret_cast<const uint4*>(rr + off);
    const bf16* rb = reinterpret_cast<const bf16*>(&ru);
    if (x) {
      const uint4 xu = *reinterpret_cast<const uint4*>(x + size_t(row) * kDim + off);
      const bf16* xb = reinterpret_cast<const bf16*>(&xu);
      bf16 nb[8];
#pragma unroll
      for (int e = 0; e < 8; e++) nb[e] = __float2bfloat16_rn(__bfloat162float(xb[e]) + __bfloat162float(rb[e]));
      ru = *reinterpret_cast<const uint4*>(nb);
      *reinterpret_cast<uint4*>(rr + off) = ru;
    }
    const bf16* sb = reinterpret_cast<const bf16*>(&ru);
#pragma unroll
    for (int e = 0; e < 8; e++) v[c][e] = __bfloat162float(sb[e]), ss = fmaf(v[c][e], v[c][e], ss);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(ss / float(kDim) + eps);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const int off = (lane + c * 32) * 8;
    const uint4 wu = *reinterpret_cast<const uint4*>(w + off);
    const bf16* wb = reinterpret_cast<const bf16*>(&wu);
    bf16 ob[8];
#pragma unroll
    for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(v[c][e] * rs * __bfloat162float(wb[e]));
    *reinterpret_cast<uint4*>(y + size_t(row) * kDim + off) = *reinterpret_cast<const uint4*>(ob);
  }
}

// one warp per row of 4096: 16 chunks of 8 a lane (lane + 32c)
__global__ void k_ln_gelu(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* y,
                          int M) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  const bf16* xr = x + size_t(row) * kOut;
  uint4 xu[16];
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < 16; c++) {
    xu[c] = *reinterpret_cast<const uint4*>(xr + (lane + c * 32) * 8);
    const bf16* xb = reinterpret_cast<const bf16*>(&xu[c]);
#pragma unroll
    for (int e = 0; e < 8; e++) s += __bfloat162float(xb[e]);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / float(kOut);
  float q = 0.f;
#pragma unroll
  for (int c = 0; c < 16; c++) {
    const bf16* xb = reinterpret_cast<const bf16*>(&xu[c]);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float d = __bfloat162float(xb[e]) - mean;
      q = fmaf(d, d, q);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float rs = rsqrtf(q / float(kOut) + 1e-5f);
#pragma unroll
  for (int c = 0; c < 16; c++) {
    const int off = (lane + c * 32) * 8;
    const uint4 wu = *reinterpret_cast<const uint4*>(w + off), bu = *reinterpret_cast<const uint4*>(b + off);
    const bf16 *xb = reinterpret_cast<const bf16*>(&xu[c]), *wb = reinterpret_cast<const bf16*>(&wu),
               *bb = reinterpret_cast<const bf16*>(&bu);
    bf16 ob[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float ln = bf16r((__bfloat162float(xb[e]) - mean) * rs * __bfloat162float(wb[e]) + __bfloat162float(bb[e]));
      ob[e] = __float2bfloat16_rn(0.5f * ln * (1.f + erff(ln * 0.70710678118654752f)));
    }
    *reinterpret_cast<uint4*>(y + size_t(row) * kOut + off) = *reinterpret_cast<const uint4*>(ob);
  }
}

__global__ void k_pixels(const uint8_t* __restrict__ bytes, const float* __restrict__ table, bf16* x, int ld, int P) {
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;  // one 8-column chunk
  const int per = ld / 8;
  if (i >= long(P) * per) return;
  const int p = int(i / per), c0 = int(i % per) * 8;
  bf16 o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int c = c0 + e;
    o[e] = c < kPatch ? __float2bfloat16_rn(table[(c / 392) * 256 + bytes[size_t(p) * kPatch + c]])
                      : __float2bfloat16_rn(0.f);
  }
  *reinterpret_cast<uint4*>(x + size_t(p) * ld + c0) = *reinterpret_cast<const uint4*>(o);
}

__global__ void k_put_rows(bf16* e, int H, const int* __restrict__ rows, int r0, int m, const bf16* __restrict__ emb) {
  const int i = blockIdx.x, row = rows[i];
  if (row < r0 || row >= r0 + m) return;
  uint4* d = reinterpret_cast<uint4*>(e + size_t(row) * H);
  const uint4* s = emb ? reinterpret_cast<const uint4*>(emb + size_t(i) * H) : nullptr;
  for (int c = threadIdx.x; c < H / 8; c += blockDim.x) d[c] = s ? s[c] : make_uint4(0, 0, 0, 0);
}

uint16_t host_bf16(float f) {  // round to nearest even (finite inputs)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

// ---- host -----------------------------------------------------------------------------------------------------------
size_t vlin_wbytes(int fmt, int n, int k) {
  return size_t(n / 8) * (k / 64) * (fmt == kWNvfp4 ? 256 : 1024);
}
size_t vlin_sbytes(int fmt, int n, int k) { return fmt == kWNvfp4 ? size_t(n / 8) * (k / 64) * 64 : 0; }

void vlin_pack_nvfp4(int n, int k, int mats, const uint8_t* const* codes, const uint8_t* const* scales, uint8_t* w,
                     uint8_t* s) {
  if (n % 128 || k % 64 || (mats != 1 && mats != 2)) qlog::fail("vision", "nvfp4 pack %d×%d (%d mats)", n, k, mats);
  const int KB = k / 64, ld = k / 2, lds = k / 16;
  for (int T = 0; T < n / 8; T++) {
    const int mat = mats == 2 ? T & 1 : 0, rb = (mats == 2 ? T >> 1 : T) * 8;  // source rows rb … rb + 7
    for (int kb = 0; kb < KB; kb++) {
      uint8_t* wd = w + (size_t(T) * KB + kb) * 256;
      uint16_t* sd = reinterpret_cast<uint16_t*>(s + (size_t(T) * KB + kb) * 64);
      for (int l = 0; l < 32; l++) {
        const int g = l >> 2, t = l & 3;
        const uint8_t* src = codes[mat] + size_t(rb + g) * ld + kb * 32;
        for (int st = 0; st < 4; st++) {
          wd[l * 8 + 2 * st] = src[st * 8 + t];          // k 16st + 2t, +1
          wd[l * 8 + 2 * st + 1] = src[st * 8 + 4 + t];  // k 16st + 8 + 2t, +1
        }
      }
      for (int g = 0; g < 8; g++)
        for (int st = 0; st < 4; st++) {
          const uint8_t b = scales[mat][size_t(rb + g) * lds + kb * 4 + st];
          sd[g * 4 + st] = host_bf16(e4m3_to_float(b) * 0x1p119f);  // exact: ≤ 4 significant bits, in range
        }
    }
  }
}

void vlin_pack_bf16(int n, int k, int k_src, const uint16_t* src, uint8_t* w) {
  if (n % 128 || k % 64 || k_src > k) qlog::fail("vision", "bf16 pack %d×%d (%d)", n, k, k_src);
  const int KB = k / 64;
  uint16_t* d = reinterpret_cast<uint16_t*>(w);
  auto at = [&](int f, int kk) -> uint16_t { return kk < k_src ? src[size_t(f) * k_src + kk] : 0; };
  for (int T = 0; T < n / 8; T++)
    for (int kb = 0; kb < KB; kb++)
      for (int st = 0; st < 4; st++)
        for (int l = 0; l < 32; l++) {
          const int g = l >> 2, t = l & 3, f = T * 8 + g, kk = kb * 64 + st * 16 + 2 * t;
          uint16_t* o = d + ((((size_t(T) * KB + kb) * 4 + st) * 32 + l) * 4);
          o[0] = at(f, kk), o[1] = at(f, kk + 1), o[2] = at(f, kk + 8), o[3] = at(f, kk + 9);
        }
}

void vis_gemm(const VLin& L, const bf16* x, int ldx, int M, bf16* y, int ldy, int epi, cudaStream_t s) {
  if (M <= 0) return;
  if (L.n % BN || L.k % BK || ldx % 8 || ldx < L.k || (epi == kEpiGlu) != (L.glu != 0))
    qlog::fail("vision", "gemm %d×%d ldx %d epi %d glu %d", L.n, L.k, ldx, epi, L.glu);
  GArgs a{x, ldx, M, L.n, L.k, L.w, L.s, L.alpha, L.bias, y, ldy};
  const dim3 grid(unsigned((M + BM - 1) / BM), unsigned(L.n / BN));
  auto go = [&](auto kern, int smem) {
    static bool set[2][2] = {};
    bool& done = set[L.fmt][epi];
    if (!done) {
      CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      done = true;
    }
    kern<<<grid, kThreads, smem, s>>>(a);
  };
  if (L.fmt == kWNvfp4)
    epi == kEpiGlu ? go(k_gemm<kWNvfp4, kEpiGlu>, smem_bytes<kWNvfp4>())
                   : go(k_gemm<kWNvfp4, kEpiBf16>, smem_bytes<kWNvfp4>());
  else
    epi == kEpiGlu ? go(k_gemm<kWBf16, kEpiGlu>, smem_bytes<kWBf16>())
                   : go(k_gemm<kWBf16, kEpiBf16>, smem_bytes<kWBf16>());
  CUDA_CHECK(cudaGetLastError());
}

int vis_attn_tiles(const int* seq_rows, int nseq, int* tiles, int cap) {
  int n = 0, start = 0;
  for (int i = 0; i < nseq; i++) {
    for (int q0 = 0; q0 < seq_rows[i]; q0 += AQ) {
      if (n >= cap) qlog::fail("vision", "attention tiles > %d", cap);
      tiles[4 * n] = start, tiles[4 * n + 1] = seq_rows[i], tiles[4 * n + 2] = q0, tiles[4 * n + 3] = 0;
      n++;
    }
    start += seq_rows[i];
  }
  return n;
}

void vis_attn(const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  if (ntiles <= 0) return;
  k_attn<<<dim3(unsigned(ntiles), kHeads), kAThreads, 0, s>>>(qkv, o, reinterpret_cast<const int4*>(tiles));
  CUDA_CHECK(cudaGetLastError());
}

void vis_rope_table(bf16* cos, bf16* sin, cudaStream_t s) {
  k_rope_table<<<(kRopeMax * 16 + 255) / 256, 256, 0, s>>>(cos, sin);
  CUDA_CHECK(cudaGetLastError());
}

void vis_qk_rope(bf16* qkv, int P, const bf16* qw, const bf16* kw, const short2* pos, const bf16* cos, const bf16* sin,
                 cudaStream_t s) {
  if (P <= 0) return;
  const long warps = long(P) * 2 * kHeads;
  k_qk_rope<<<unsigned((warps * 32 + 255) / 256), 256, 0, s>>>(qkv, P, qw, kw, pos, cos, sin);
  CUDA_CHECK(cudaGetLastError());
}

void vis_add_rms(const bf16* x, bf16* r, const bf16* w, float eps, bf16* y, int P, cudaStream_t s) {
  if (P <= 0) return;
  k_add_rms<<<unsigned((long(P) * 32 + 255) / 256), 256, 0, s>>>(x, r, w, eps, y, P);
  CUDA_CHECK(cudaGetLastError());
}

void vis_ln_gelu(const bf16* x, const bf16* w, const bf16* b, bf16* y, int M, cudaStream_t s) {
  if (M <= 0) return;
  k_ln_gelu<<<unsigned((long(M) * 32 + 255) / 256), 256, 0, s>>>(x, w, b, y, M);
  CUDA_CHECK(cudaGetLastError());
}

void vis_pixels(const uint8_t* bytes, const float* table, bf16* x, int ld, int P, cudaStream_t s) {
  if (P <= 0) return;
  if (ld % 8 || ld < kPatch) qlog::fail("vision", "pixels ld %d", ld);
  const long n = long(P) * (ld / 8);
  k_pixels<<<unsigned((n + 255) / 256), 256, 0, s>>>(bytes, table, x, ld, P);
  CUDA_CHECK(cudaGetLastError());
}

void vis_put_rows(bf16* e, int H, const int* rows, int n, int r0, int m, const bf16* emb, cudaStream_t s) {
  if (n <= 0) return;
  k_put_rows<<<unsigned(n), 128, 0, s>>>(e, H, rows, r0, m, emb);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace glm53f::vis
