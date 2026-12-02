// dhead.cu — the MTP drafter's glue kernels (contract: dhead.h).
#include "kernels/dhead/dhead.h"

#include <algorithm>

#include "core/log.h"
#include "kernels/misc/p380_pdl.cuh"  // p380::launch (the programmatic launch)
#include "model/patches.h"

namespace glm53f::dhead {
namespace {

constexpr int kT = 256;                 // threads a row
constexpr int kMaxVec = kH / 8 / kT;    // 16-byte vectors a thread at most (n ≤ 4096)

// P3000 mtp_pdl: a kernel's PDL instance lets its dependent launch at once (griddepcontrol.launch_dependents: e.g. the
// next GEMM becomes resident and streams its first weights under this kernel) and waits for its predecessors
// (griddepcontrol.wait) before it reads anything they write or writes anything — only read-only weights before that.
// The rest is the base's code: the same bits.
template <bool PDL>
__device__ __forceinline__ void pdl_trigger() {
  if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;\n" :::);
}
template <bool PDL>
__device__ __forceinline__ void pdl_wait() {
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
template <typename... P, typename... A>
void go(void (*kp)(P...), void (*kb)(P...), dim3 g, dim3 b, cudaStream_t s, A... a) {
  if (patch::on(patch::mtp_pdl)) p380::launch(kp, g, b, 0, s, a...);
  else kb<<<g, b, 0, s>>>(static_cast<P>(a)...);
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ void unpack(const uint4& v, float f[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 t = __bfloat1622float2(p[i]);
    f[2 * i] = t.x, f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 pack(const float f[8]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) p[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return v;
}

// Σ over the CTA in a fixed tree: each thread's partial, xor 16 … 1 inside a warp, then the 8 warps in order
__device__ __forceinline__ float block_sum(float v, float* sm) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sm[w] = v;
  __syncthreads();
  float t = sm[0];
#pragma unroll
  for (int i = 1; i < kT / 32; i++) t += sm[i];
  return t;
}

// one row of n columns (nv = n / 8 vectors): x (16-byte aligned) → y = bf16((x · rs) · w); xf: the row's values
__device__ __forceinline__ void norm_row(const float (*xf)[8], int nv, const bf16* w, uint4* y, float* sm) {
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < kMaxVec; j++) {
    const int v = threadIdx.x + j * kT;
    if (v < nv)
#pragma unroll
      for (int i = 0; i < 8; i++) ss = fmaf(xf[j][i], xf[j][i], ss);
  }
  const float rs = rsqrtf(block_sum(ss, sm) / float(nv * 8) + kEps);
#pragma unroll
  for (int j = 0; j < kMaxVec; j++) {
    const int v = threadIdx.x + j * kT;
    if (v >= nv) continue;
    float wf[8], o[8];
    unpack(reinterpret_cast<const uint4*>(w)[v], wf);
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = (xf[j][i] * rs) * wf[i];
    y[v] = pack(o);
  }
}

template <bool PDL>
__global__ void __launch_bounds__(kT) k_embed(const bf16* __restrict__ table, int off, int rows,
                                               const int* __restrict__ ids, const int* __restrict__ pos,
                                               bf16* __restrict__ e) {
  pdl_trigger<PDL>();
  pdl_wait<PDL>();
  const int m = blockIdx.x;
  const int id = ids[m] - off;
  const bool on = id >= 0 && id < rows && !(pos && pos[m] == 0);
  uint4* out = reinterpret_cast<uint4*>(e + size_t(m) * kH);
  const uint4* src = reinterpret_cast<const uint4*>(table + size_t(on ? id : 0) * kH);
  for (int v = threadIdx.x; v < kH / 8; v += kT) out[v] = on ? src[v] : make_uint4(0, 0, 0, 0);
}

template <bool PDL>
__global__ void __launch_bounds__(kT) k_eh_in(const bf16* __restrict__ e, const bf16* const* __restrict__ hp,
                                               const bf16* __restrict__ h, long ldh, const bf16* __restrict__ we,
                                               const bf16* __restrict__ wh, bf16* __restrict__ x8) {
  __shared__ float sm[kT / 32];
  pdl_trigger<PDL>();
  pdl_wait<PDL>();
  const int m = blockIdx.x;
  const bf16* hr = hp ? hp[m] : h + size_t(m) * ldh;
  float xf[kMaxVec][8];
  for (int half = 0; half < 2; half++) {
    const uint4* src = reinterpret_cast<const uint4*>(half ? hr : e + size_t(m) * kH);
#pragma unroll
    for (int j = 0; j < kMaxVec; j++) unpack(src[threadIdx.x + j * kT], xf[j]);
    norm_row(xf, kH / 8, half ? wh : we, reinterpret_cast<uint4*>(x8 + size_t(m) * 2 * kH + half * kH), sm);
  }
}

// CP: also cy row m = c row r (rows of 4096 bf16: rmsnorm_cp)
template <bool PDL, bool CP = false>
__global__ void __launch_bounds__(kT) k_rmsnorm(const bf16* __restrict__ x, long ldx, const int* __restrict__ rows,
                                                 const bf16* __restrict__ w, int nv, bf16* __restrict__ y, long ldy,
                                                 const bf16* __restrict__ c = nullptr, bf16* __restrict__ cy = nullptr) {
  __shared__ float sm[kT / 32];
  pdl_trigger<PDL>();
  pdl_wait<PDL>();
  const int m = blockIdx.x, r = rows ? rows[m] : m;
  if constexpr (CP) {
    const uint4* cs = reinterpret_cast<const uint4*>(c + size_t(r) * kH);
    uint4* cd = reinterpret_cast<uint4*>(cy + size_t(m) * kH);
    for (int v = threadIdx.x; v < kH / 8; v += kT) cd[v] = cs[v];
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + size_t(r) * ldx);
  float xf[kMaxVec][8];
#pragma unroll
  for (int j = 0; j < kMaxVec; j++) {
    const int v = threadIdx.x + j * kT;
    if (v < nv) unpack(src[v], xf[j]);
  }
  norm_row(xf, nv, w, reinterpret_cast<uint4*>(y + size_t(m) * ldy), sm);
}

template <bool PDL>
__global__ void __launch_bounds__(kT) k_add_rmsnorm(const bf16* __restrict__ a, const bf16* __restrict__ res,
                                                     const int* __restrict__ rows, const bf16* __restrict__ w,
                                                     bf16* __restrict__ rr, bf16* __restrict__ y) {
  __shared__ float sm[kT / 32];
  pdl_trigger<PDL>();
  pdl_wait<PDL>();
  const int m = blockIdx.x, r = rows ? rows[m] : m;
  const uint4* av = reinterpret_cast<const uint4*>(a + size_t(m) * kH);
  const uint4* bv = reinterpret_cast<const uint4*>(res + size_t(r) * kH);
  float xf[kMaxVec][8];
#pragma unroll
  for (int j = 0; j < kMaxVec; j++) {
    const int v = threadIdx.x + j * kT;
    float fa[8], fb[8];
    unpack(av[v], fa), unpack(bv[v], fb);
#pragma unroll
    for (int i = 0; i < 8; i++) xf[j][i] = __bfloat162float(__float2bfloat16_rn(fa[i] + fb[i]));
    if (rr) reinterpret_cast<uint4*>(rr + size_t(m) * kH)[v] = pack(xf[j]);
  }
  norm_row(xf, kH / 8, w, reinterpret_cast<uint4*>(y + size_t(m) * kH), sm);
}

// ---- kv_b FP8 direct ----------------------------------------------------------------------------------------------
constexpr int kLat = 512, kNope = 256, kHeads = 32, kMt = 16;  // kMt: rows a launch (more: launches of 16)

__device__ __forceinline__ void fp8x16(const uint4& v, float sc, float f[16]) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
#pragma unroll
  for (int i = 0; i < 16; i++) {
    __nv_fp8_e4m3 x;
    x.__x = b[i];
    f[i] = float(x) * sc;
  }
}
__device__ __forceinline__ float ue8m0(uint8_t s) { return __int_as_float(s == 0 ? 0x00400000 : (int(s) << 23)); }

// grid (32 heads, 4 column quarters of 128), 256 threads: warp w, lane = r·8 + c → rows k = 32i + 4w + r (i < 8),
// columns 128·quarter + 16c … +15
template <bool PDL>
__global__ void __launch_bounds__(256) k_absorb8(const bf16* __restrict__ q, long ldq, const uint8_t* __restrict__ w,
                                                  const uint8_t* __restrict__ sc, int M, bf16* __restrict__ out) {
  constexpr int kT4 = 4;  // rows a pass (the weights stay in registers across passes)
  __shared__ float sq[kMt][kNope];
  __shared__ float red[8][kT4][128];
  pdl_trigger<PDL>();
  const int h = blockIdx.x, qt = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  const int r = lane >> 3, c = lane & 7, col = 128 * qt + 16 * c;
  uint4 wv[8];
  uint8_t sv[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int k = 32 * i + 4 * wp + r;
    const size_t row = size_t(512) * h + k;
    wv[i] = *reinterpret_cast<const uint4*>(w + row * kLat + col);
    sv[i] = sc[row * (kLat / 32) + col / 32];
  }
  pdl_wait<PDL>();
  for (int i = tid; i < M * kNope; i += 256)
    sq[i / kNope][i % kNope] = __bfloat162float(q[size_t(i / kNope) * ldq + kNope * h + i % kNope]);
  __syncthreads();
  for (int m0 = 0; m0 < M; m0 += kT4) {
    float acc[kT4][16];
#pragma unroll
    for (int m = 0; m < kT4; m++)
#pragma unroll
      for (int j = 0; j < 16; j++) acc[m][j] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float f[16];
      fp8x16(wv[i], ue8m0(sv[i]), f);
      const int k = 32 * i + 4 * wp + r;
#pragma unroll
      for (int m = 0; m < kT4; m++) {
        const float x = m0 + m < M ? sq[m0 + m][k] : 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) acc[m][j] = fmaf(x, f[j], acc[m][j]);
      }
    }
#pragma unroll
    for (int m = 0; m < kT4; m++)
#pragma unroll
      for (int j = 0; j < 16; j++) {
        float v = acc[m][j];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (r == 0) red[wp][m][16 * c + j] = v;
      }
    __syncthreads();
    const int mn = min(kT4, M - m0);
    for (int i = tid; i < mn * 128; i += 256) {
      const int m = i / 128, n = i % 128;
      float t = red[0][m][n];
#pragma unroll
      for (int x = 1; x < 8; x++) t += red[x][m][n];
      out[(size_t(m0 + m) * kHeads + h) * kLat + 128 * qt + n] = __float2bfloat16_rn(t);
    }
    __syncthreads();
  }
}

// grid (32 heads, 4 quarters of 64 v rows), 256 threads: warp w rows v = 64·quarter + 8w … +7, lane l columns 16l … +15
template <bool PDL>
__global__ void __launch_bounds__(256) k_vup8(const bf16* __restrict__ ol, const uint8_t* __restrict__ w,
                                               const uint8_t* __restrict__ sc, int M, bf16* __restrict__ o, long ldo) {
  __shared__ float so[kMt][kLat];
  pdl_trigger<PDL>();
  const int h = blockIdx.x, qt = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  uint4 wv[8];
  uint8_t sv[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const size_t row = size_t(512) * h + kNope + 64 * qt + 8 * wp + i;
    wv[i] = *reinterpret_cast<const uint4*>(w + row * kLat + 16 * lane);
    sv[i] = sc[row * (kLat / 32) + lane / 2];
  }
  pdl_wait<PDL>();
  for (int i = tid; i < M * kLat; i += 256) so[i / kLat][i % kLat] = __bfloat162float(ol[(size_t(i / kLat) * kHeads + h) * kLat + i % kLat]);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float f[16];
    fp8x16(wv[i], ue8m0(sv[i]), f);
    const int v = 64 * qt + 8 * wp + i;
    for (int m = 0; m < M; m++) {
      float t = 0.f;
#pragma unroll
      for (int j = 0; j < 16; j++) t = fmaf(so[m][16 * lane + j], f[j], t);
#pragma unroll
      for (int x = 16; x; x >>= 1) t += __shfl_xor_sync(0xffffffffu, t, x);
      if (lane == 0) o[size_t(m) * ldo + kNope * h + v] = __float2bfloat16_rn(t);
    }
  }
}

// grid (chunks, B): each CTA copies kQsChunk float4 of row b
constexpr int kQsChunk = 2048;
__global__ void __launch_bounds__(256) k_qs_rows(const float4* __restrict__ lf, int V4, const int* __restrict__ slot,
                                                  const float* __restrict__ temp, float4* __restrict__ qs, long ld4,
                                                  long k4) {
  const int b = blockIdx.y;
  if (!(temp[b] > 0.f)) return;
  const float4* src = lf + size_t(b) * V4;
  float4* dst = qs + size_t(slot[b]) * ld4 + k4;
  const int e = min(V4, int(blockIdx.x + 1) * kQsChunk);
  for (int i = int(blockIdx.x) * kQsChunk + threadIdx.x; i < e; i += 256) dst[i] = src[i];
}

__global__ void k_spin(long long ns) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    __nanosleep(200);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while ((long long)(t - t0) < ns);
}

}  // namespace

void t_spin(long long ns, cudaStream_t s) {
  if (ns <= 0) return;
  k_spin<<<1, 32, 0, s>>>(ns);
  CUDA_CHECK(cudaGetLastError());
}

void qs_rows(const float* lf, int B, int V, const int* slot, const float* temp, float* qs, long ldslot, int k,
             cudaStream_t s) {
  if (V % 4 || ldslot % 4) qlog::fail("dhead", "qs_rows: V %d, ldslot %ld", V, ldslot);
  if (B <= 0) return;
  const int V4 = V / 4;
  k_qs_rows<<<dim3((V4 + kQsChunk - 1) / kQsChunk, B), 256, 0, s>>>(
      reinterpret_cast<const float4*>(lf), V4, slot, temp, reinterpret_cast<float4*>(qs), ldslot / 4, long(k) * V4);
  CUDA_CHECK(cudaGetLastError());
}

void absorb8(const bf16* q, long ldq, const uint8_t* w, const uint8_t* sc, int M, bf16* q_lat, cudaStream_t s) {
  for (int m0 = 0; m0 < M; m0 += kMt)
    go(k_absorb8<true>, k_absorb8<false>, dim3(kHeads, 4), dim3(256), s, q + size_t(m0) * ldq, ldq, w, sc,
       std::min(kMt, M - m0), q_lat + size_t(m0) * kHeads * kLat);
}

void vup8(const bf16* o_lat, const uint8_t* w, const uint8_t* sc, int M, bf16* o, long ldo, cudaStream_t s) {
  for (int m0 = 0; m0 < M; m0 += kMt)
    go(k_vup8<true>, k_vup8<false>, dim3(kHeads, 4), dim3(256), s, o_lat + size_t(m0) * kHeads * kLat, w, sc,
       std::min(kMt, M - m0), o + size_t(m0) * ldo, ldo);
}

void embed(const bf16* table, int off, int rows, const int* ids, const int* pos, int M, bf16* e, cudaStream_t s) {
  if (M > 0) go(k_embed<true>, k_embed<false>, dim3(M), dim3(kT), s, table, off, rows, ids, pos, e);
}

void eh_in(const bf16* e, const bf16* const* hp, const bf16* h, long ldh, const bf16* we, const bf16* wh, int M,
           bf16* x8, cudaStream_t s) {
  if (!hp && ldh % 8) qlog::fail("dhead", "eh_in: ldh %ld", ldh);
  if (M > 0) go(k_eh_in<true>, k_eh_in<false>, dim3(M), dim3(kT), s, e, hp, h, ldh, we, wh, x8);
}

void rmsnorm(const bf16* x, long ldx, const int* rows, const bf16* w, int n, int M, bf16* y, long ldy, cudaStream_t s) {
  if (n % 8 || n > kH || ldx % 8 || ldy % 8) qlog::fail("dhead", "rmsnorm: n %d ldx %ld ldy %ld", n, ldx, ldy);
  if (M > 0)
    go(k_rmsnorm<true>, k_rmsnorm<false>, dim3(M), dim3(kT), s, x, ldx, rows, w, n / 8, y, ldy, (const bf16*)nullptr,
       (bf16*)nullptr);
}

void rmsnorm_cp(const bf16* x, long ldx, const int* rows, const bf16* w, int n, int M, bf16* y, long ldy, const bf16* c,
                bf16* cy, cudaStream_t s) {
  if (n % 8 || n > kH || ldx % 8 || ldy % 8) qlog::fail("dhead", "rmsnorm_cp: n %d ldx %ld ldy %ld", n, ldx, ldy);
  if (M > 0) go(k_rmsnorm<true, true>, k_rmsnorm<false, true>, dim3(M), dim3(kT), s, x, ldx, rows, w, n / 8, y, ldy, c, cy);
}

void add_rmsnorm(const bf16* a, const bf16* res, const int* rows, const bf16* w, int M, bf16* rr, bf16* y,
                 cudaStream_t s) {
  if (M > 0) go(k_add_rmsnorm<true>, k_add_rmsnorm<false>, dim3(M), dim3(kT), s, a, res, rows, w, rr, y);
}

}  // namespace glm53f::dhead
