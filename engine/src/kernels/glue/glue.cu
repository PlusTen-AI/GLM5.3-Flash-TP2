// glue.cu — contract: glue.h.
#include "kernels/glue/glue.h"

#include "core/log.h"
#include "kernels/misc/p380_pdl.cuh"  // p380::enter / launch (P4001)

namespace glm53f {
namespace {

__device__ __forceinline__ void unpack8(const uint4& v, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 t = __bfloat1622float2(p[i]);
    f[2 * i] = t.x, f[2 * i + 1] = t.y;
  }
}

// one warp a (row, part): lanes own 8-element vectors l, l + 32, …
__device__ __forceinline__ void rms_warp(const bf16* x, int n, const bf16* w, bf16* y, float eps) {
  const int lane = threadIdx.x & 31, nv = n / 8;
  float s = 0.f;
  for (int v = lane; v < nv; v += 32) {
    float f[8];
    unpack8(*reinterpret_cast<const uint4*>(x + 8 * v), f);
#pragma unroll
    for (int i = 0; i < 8; i++) s = fmaf(f[i], f[i], s);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float r = rsqrtf(s / float(n) + eps);
  for (int v = lane; v < nv; v += 32) {
    float f[8], g[8];
    unpack8(*reinterpret_cast<const uint4*>(x + 8 * v), f);
    unpack8(*reinterpret_cast<const uint4*>(w + 8 * v), g);
    uint4 o;
    __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; i++) q[i] = __floats2bfloat162_rn((f[2 * i] * r) * g[2 * i], (f[2 * i + 1] * r) * g[2 * i + 1]);
    *reinterpret_cast<uint4*>(y + 8 * v) = o;
  }
}

template <bool PDL>
__global__ void __launch_bounds__(64) k_rms_pair(const bf16* __restrict__ x, long ldx, int na, const bf16* __restrict__ wa,
                                                 bf16* __restrict__ ya, long lda, int nb, const bf16* __restrict__ wb,
                                                 bf16* __restrict__ yb, long ldb, float eps) {
  if constexpr (PDL) p380::enter();  // (P4001)
  const int m = blockIdx.x, part = threadIdx.x >> 5;
  if (part == 0) rms_warp(x + size_t(m) * ldx, na, wa, ya + size_t(m) * lda, eps);
  else if (nb) rms_warp(x + size_t(m) * ldx + na, nb, wb, yb + size_t(m) * ldb, eps);
}

__global__ void __launch_bounds__(256) k_embed(const bf16* __restrict__ table, int lo, int rows, int H,
                                               const int* __restrict__ ids, bf16* __restrict__ e) {
  const int m = blockIdx.x, id = ids[m] - lo;
  uint4* d = reinterpret_cast<uint4*>(e + size_t(m) * H);
  const bool in = id >= 0 && id < rows;
  const uint4* s = reinterpret_cast<const uint4*>(table + size_t(in ? id : 0) * H);
  for (int v = threadIdx.x; v < H / 8; v += blockDim.x) d[v] = in ? s[v] : make_uint4(0, 0, 0, 0);
}

}  // namespace

void rms_pair(const bf16* x, long ldx, int M, int na, const bf16* wa, bf16* ya, long lda, int nb, const bf16* wb,
              bf16* yb, long ldb, float eps, cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  if (na % 256 || nb % 256 || ldx % 8 || lda % 8 || (nb && ldb % 8))
    qlog::fail("glue", "rms_pair: widths %d / %d, strides %ld / %ld / %ld", na, nb, ldx, lda, ldb);
  if (pdl) p380::launch(k_rms_pair<true>, dim3(M), dim3(64), 0, s, x, ldx, na, wa, ya, lda, nb, wb, yb, ldb, eps);
  else k_rms_pair<false><<<M, 64, 0, s>>>(x, ldx, na, wa, ya, lda, nb, wb, yb, ldb, eps);
  CUDA_CHECK(cudaGetLastError());
}

void rms_rows(const bf16* x, long ldx, int M, int n, const bf16* w, bf16* y, long ldy, float eps, cudaStream_t s) {
  rms_pair(x, ldx, M, n, w, y, ldy, 0, nullptr, nullptr, 8, eps, s);
}

void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s) {
  if (M <= 0) return;
  if (H % 8) qlog::fail("glue", "embed_half: H %d", H);
  k_embed<<<M, 256, 0, s>>>(table, lo, rows, H, ids, e);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace glm53f
