// dflash.cu — the DFlash2 drafter's kernels (contract: dflash.h).
#include "kernels/dflash/dflash.h"

#include <cmath>
#include <vector>

#include "core/log.h"

namespace glm53f::dfl {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct SC {  // kernels/sample SparseCand
  int id;
  float x;
};

__constant__ float c_inv[kHd / 2];  // RoPE inv_freq (θ 10000, neox, 128 dims)
bool g_inv = false;
void inv_init() {
  if (g_inv) return;
  float h[kHd / 2];
  // vLLM RotaryEmbedding._compute_inv_freq: 1 / base^(arange(0, 128, 2) / 128) in fp32
  for (int i = 0; i < kHd / 2; i++) h[i] = 1.0f / std::pow(10000.0f, float(2 * i) / float(kHd));
  CUDA_CHECK(cudaMemcpyToSymbol(c_inv, h, sizeof h));
  g_inv = true;
}

// ---- aux ----------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_aux(const bf16* __restrict__ R, int l, bf16* __restrict__ aux) {
  const size_t m = blockIdx.x;
  const int i = threadIdx.x * 8;
  const bf16* r = R + m * 4 * kH + i;
  uint4 a[4];
#pragma unroll
  for (int j = 0; j < 4; j++) a[j] = *reinterpret_cast<const uint4*>(r + size_t(j) * kH);
  uint4 o;
  const bf16* x0 = reinterpret_cast<const bf16*>(&a[0]);
  const bf16* x1 = reinterpret_cast<const bf16*>(&a[1]);
  const bf16* x2 = reinterpret_cast<const bf16*>(&a[2]);
  const bf16* x3 = reinterpret_cast<const bf16*>(&a[3]);
  bf16* y = reinterpret_cast<bf16*>(&o);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(b2f(x0[e]), b2f(x1[e])), b2f(x2[e])), b2f(x3[e]));
    y[e] = f2b(__fmul_rn(s, 0.25f));
  }
  *reinterpret_cast<uint4*>(aux + (m * kLayers + l) * kH + i) = o;
}

// ---- grouped conv ---------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_conv2(const bf16* __restrict__ x, const bf16* __restrict__ coef, int side,
                                               const bf16* __restrict__ base, int R, bf16* __restrict__ y) {
  const int m = blockIdx.x;
  const int c0 = (blockIdx.y * 256 + threadIdx.x) * 8;
  const int g = c0 / 16, pos = m % R;
  const bf16* cf = coef + size_t(m) * 1024 + side * 512;
  const float d0 = b2f(cf[g]), d1 = b2f(cf[256 + g]);
  const uint4 xv = *reinterpret_cast<const uint4*>(x + size_t(m) * kH + c0);
  const uint4 b0 = *reinterpret_cast<const uint4*>(base + c0);
  const uint4 b1 = *reinterpret_cast<const uint4*>(base + kH + c0);
  uint4 pv = make_uint4(0, 0, 0, 0);
  if (pos >= 1) pv = *reinterpret_cast<const uint4*>(x + size_t(m - 1) * kH + c0);
  const bf16 *xe = reinterpret_cast<const bf16*>(&xv), *pe = reinterpret_cast<const bf16*>(&pv);
  const bf16 *b0e = reinterpret_cast<const bf16*>(&b0), *b1e = reinterpret_cast<const bf16*>(&b1);
  uint4 o;
  bf16* ye = reinterpret_cast<bf16*>(&o);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    float acc = __fmul_rn(__fadd_rn(b2f(b0e[e]), d0), b2f(xe[e]));
    if (pos >= 1) acc = __fmaf_rn(__fadd_rn(b2f(b1e[e]), d1), b2f(pe[e]), acc);
    ye[e] = f2b(acc);
  }
  *reinterpret_cast<uint4*>(y + size_t(m) * kH + c0) = o;
}

// ---- q / k norm + rope ------------------------------------------------------------------------------------------------
__global__ void k_qknr(bf16* x, long ld, long lstride, int h0, int nh, const bf16* __restrict__ w,
                       const int* __restrict__ pos, int rope) {
  const int m = blockIdx.x, l = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (h >= nh) return;
  bf16* p = x + size_t(m) * ld + size_t(l) * lstride + size_t(h0 + h) * kHd;
  const bf16* wl = w + l * kHd;
  const int e = 2 * lane;
  const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(p + e);
  const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(p + 64 + e);
  const float a0 = __low2float(va), a1 = __high2float(va), c0 = __low2float(vb), c1 = __high2float(vb);
  float ss = __fmul_rn(a0, a0);
  ss = __fmaf_rn(a1, a1, ss);
  ss = __fmaf_rn(c0, c0, ss);
  ss = __fmaf_rn(c1, c1, ss);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, float(kHd)), 1e-5f));
  const float n0 = bfr(__fmul_rn(__fmul_rn(a0, r), b2f(wl[e])));
  const float n1 = bfr(__fmul_rn(__fmul_rn(a1, r), b2f(wl[e + 1])));
  const float n2 = bfr(__fmul_rn(__fmul_rn(c0, r), b2f(wl[64 + e])));
  const float n3 = bfr(__fmul_rn(__fmul_rn(c1, r), b2f(wl[65 + e])));
  float o0 = n0, o1 = n1, o2 = n2, o3 = n3;
  if (rope) {
    const float pf = float(pos[m]);
    float s0, k0, s1, k1;
    sincosf(__fmul_rn(pf, c_inv[e]), &s0, &k0);
    sincosf(__fmul_rn(pf, c_inv[e + 1]), &s1, &k1);
    s0 = bfr(s0), k0 = bfr(k0), s1 = bfr(s1), k1 = bfr(k1);
    o0 = __fsub_rn(__fmul_rn(n0, k0), __fmul_rn(n2, s0));
    o2 = __fadd_rn(__fmul_rn(n2, k0), __fmul_rn(n0, s0));
    o1 = __fsub_rn(__fmul_rn(n1, k1), __fmul_rn(n3, s1));
    o3 = __fadd_rn(__fmul_rn(n3, k1), __fmul_rn(n1, s1));
  }
  *reinterpret_cast<__nv_bfloat162*>(p + e) = __floats2bfloat162_rn(o0, o1);
  *reinterpret_cast<__nv_bfloat162*>(p + 64 + e) = __floats2bfloat162_rn(o2, o3);
}

// ---- ring store ---------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_ring(const bf16* __restrict__ k, const bf16* __restrict__ v, long ld,
                                              const int* __restrict__ slot, const int* __restrict__ pos, uint8_t* base,
                                              long long stride) {
  const int m = blockIdx.x, t = threadIdx.x;
  const int hd = t >> 5, part = (t >> 4) & 1, off = (t & 15) * 8;
  const bf16* src = (part ? v : k) + size_t(m) * ld + hd * kHd + off;
  uint8_t* dst = base + slot[m] * stride + size_t(pos[m] % kRing) * kPosBytes + hd * 512 + part * 256 + off * 2;
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}

// ---- block attention ------------------------------------------------------------------------------------------------
constexpr int kQN = kMaxRows * 4;     // query vectors a CTA at most (rows × 4 heads of a kv head)
constexpr int kKs = kHd + 2;          // K row stride in shared memory (bf16): conflict-free word reads
constexpr int kSs = kChunk + 1;       // score row stride (fp32)
constexpr int kWsE = 132;             // floats a partial: m, l, o[128], pad
constexpr size_t kAttnSmem = size_t(kQN) * kHd * 2 + size_t(kChunk) * kKs * 2 + size_t(kChunk) * kHd * 2 +
                             size_t(kQN) * kSs * 4;

__device__ __forceinline__ void key_range(int p0, int R, int& lo, int& n) {
  lo = max(0, p0 - (kWin - 1));
  n = p0 + R - lo;
}

__global__ void __launch_bounds__(128) k_attn(const bf16* __restrict__ q, long ldq, const int* __restrict__ p0s,
                                              const int* __restrict__ slots, int R, const uint8_t* __restrict__ base,
                                              long long stride, float* __restrict__ ws) {
  extern __shared__ __align__(16) uint8_t sm[];
  bf16* Qs = reinterpret_cast<bf16*>(sm);                       // [kQN][128]
  bf16* Ks = Qs + kQN * kHd;                                    // [64][130]
  bf16* Vs = Ks + kChunk * kKs;                                 // [64][128]
  float* S = reinterpret_cast<float*>(Vs + kChunk * kHd);       // [kQN][65]
  const int c = blockIdx.x, g = blockIdx.y, b = blockIdx.z, t = threadIdx.x;
  const int p0 = p0s[b], sl = slots[b];
  int lo, nk;
  key_range(p0, R, lo, nk);
  const int nc = (nk + kChunk - 1) / kChunk;
  if (c >= nc) return;
  const int k0 = lo + c * kChunk, kn = min(kChunk, lo + nk - k0);
  const int QN = R * 4;
  // q rows (j, head 4g + hl) → Qs[j·4 + hl]
  for (int i = t; i < QN * 16; i += 128) {
    const int qi = i >> 4, part = i & 15, j = qi >> 2, hl = qi & 3;
    *reinterpret_cast<uint4*>(Qs + qi * kHd + part * 8) =
        *reinterpret_cast<const uint4*>(q + size_t(b * R + j) * ldq + (g * 4 + hl) * kHd + part * 8);
  }
  // keys / values of this kv head
  const uint8_t* sb = base + sl * stride + g * 512;
  for (int i = t; i < kChunk * 32; i += 128) {
    const int kk = i >> 5, part = (i >> 4) & 1, off = (i & 15) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (kk < kn) v = *reinterpret_cast<const uint4*>(sb + size_t((k0 + kk) % kRing) * kPosBytes + part * 256 + off * 2);
    if (part == 0) {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
      uint32_t* d = reinterpret_cast<uint32_t*>(Ks + kk * kKs + off);
      d[0] = w[0], d[1] = w[1], d[2] = w[2], d[3] = w[3];
    } else {
      *reinterpret_cast<uint4*>(Vs + kk * kHd + off) = v;
    }
  }
  __syncthreads();
  const float scale = 0.08838834764831845f;  // 1/√128
  for (int pr = t; pr < QN * kChunk; pr += 128) {
    const int qi = pr / kChunk, kk = pr % kChunk, j = qi >> 2;
    float s = -INFINITY;
    const int kp = k0 + kk;
    if (kk < kn && kp >= p0 + j - (kWin - 1)) {
      const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(Qs + qi * kHd);
      const __nv_bfloat162* kv = reinterpret_cast<const __nv_bfloat162*>(Ks + kk * kKs);
      float acc = 0.f;
#pragma unroll 8
      for (int d = 0; d < kHd / 2; d++) {
        const float2 x = __bfloat1622float2(a[d]), y = __bfloat1622float2(kv[d]);
        acc = __fmaf_rn(x.x, y.x, acc);
        acc = __fmaf_rn(x.y, y.y, acc);
      }
      s = __fmul_rn(acc, scale);
    }
    S[qi * kSs + kk] = s;
  }
  __syncthreads();
  // partial softmax: one warp a query vector
  const int wp = t >> 5, lane = t & 31;
  float* wb = ws + ((size_t(b) * kKvh + g) * kMaxChunks + c) * kQN * kWsE;
  for (int qi = wp; qi < QN; qi += 4) {
    float m = fmaxf(S[qi * kSs + lane], S[qi * kSs + lane + 32]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f;
    for (int kk = lane; kk < kChunk; kk += 32) {
      const float s = S[qi * kSs + kk];
      const float e = m == -INFINITY ? 0.f : expf(s - m);
      S[qi * kSs + kk] = e;
      l += e;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) wb[qi * kWsE] = m, wb[qi * kWsE + 1] = l;
  }
  __syncthreads();
  // o = P · V: thread t = dimension d
  for (int qi = 0; qi < QN; qi++) {
    float acc = 0.f;
    for (int kk = 0; kk < kn; kk++) acc = __fmaf_rn(S[qi * kSs + kk], b2f(Vs[kk * kHd + t]), acc);
    wb[qi * kWsE + 4 + t] = acc;
  }
}

__global__ void __launch_bounds__(128) k_attn_merge(const int* __restrict__ p0s, int R, const float* __restrict__ ws,
                                                    bf16* __restrict__ o) {
  const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int b = row / R, j = row % R, g = h >> 2, hl = h & 3, qi = j * 4 + hl;
  int lo, nk;
  key_range(p0s[b], R, lo, nk);
  const int nc = (nk + kChunk - 1) / kChunk;
  const float* wb = ws + (size_t(b) * kKvh + g) * kMaxChunks * kQN * kWsE + size_t(qi) * kWsE;
  float M = -INFINITY;
  for (int c = 0; c < nc; c++) M = fmaxf(M, wb[size_t(c) * kQN * kWsE]);
  float L = 0.f, acc = 0.f;
  for (int c = 0; c < nc; c++) {
    const float* e = wb + size_t(c) * kQN * kWsE;
    const float mc = e[0];
    const float w = mc == -INFINITY ? 0.f : expf(mc - M);
    L = __fmaf_rn(w, e[1], L);
    acc = __fmaf_rn(w, e[4 + d], acc);
  }
  o[size_t(row) * (kQh * kHd) + h * kHd + d] = f2b(__fdiv_rn(acc, L));
}

// ---- candidates ---------------------------------------------------------------------------------------------------
__global__ void k_cand_pack(const SC* __restrict__ rec, int R, SC* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= R * kTopK) return;
  out[i] = rec[size_t(i / kTopK) * 65 + i % kTopK];
}
__device__ __forceinline__ bool above(const SC& a, const SC& b) { return a.x > b.x || (a.x == b.x && a.id < b.id); }
__global__ void k_cand_merge(const SC* __restrict__ both, int R, int* __restrict__ ids, float* __restrict__ x) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  const SC* a = both + size_t(r) * 2 * kTopK;
  const SC* c = a + kTopK;
  int i = 0, j = 0;
  for (int k = 0; k < kTopK; k++) {
    const SC& p = (j >= kTopK || (i < kTopK && above(a[i], c[j]))) ? a[i++] : c[j++];
    ids[size_t(r) * kTopK + k] = p.id;
    x[size_t(r) * kTopK + k] = p.x;
  }
}

// ---- selector edges -------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_edges(const bf16* __restrict__ pred, const bf16* __restrict__ succ,
                                               const int* __restrict__ ids, const float* __restrict__ x,
                                               const bf16* __restrict__ hp, const int* __restrict__ anchor, int N,
                                               float* __restrict__ S) {
  __shared__ float W[kTopK][kRank + 1], U[kTopK][kRank + 1];
  const int bt = blockIdx.x, b = bt / N, st = bt % N, t = threadIdx.x;
  const int* cid = ids + size_t(bt) * kTopK;
  for (int i = t; i < kTopK * kRank; i += 256) {
    const int p = i / kRank, r = i % kRank;
    const int qid = st == 0 ? anchor[b] : ids[size_t(bt - 1) * kTopK + p];
    W[p][r] = bfr(__fmul_rn(b2f(pred[size_t(qid) * kRank + r]), b2f(hp[size_t(bt) * kRank + r])));
    U[p][r] = b2f(succ[size_t(cid[p]) * kRank + r]);
  }
  __syncthreads();
  const int p = t >> 4, cc = t & 15;
  float acc = 0.f;
  for (int r = 0; r < kRank; r++) acc = __fmaf_rn(W[p][r], U[cc][r], acc);
  S[(size_t(bt) * kTopK + p) * kTopK + cc] = __fadd_rn(x[size_t(bt) * kTopK + cc], acc);
}

// ---- walk rows ----------------------------------------------------------------------------------------------------
__global__ void k_walk(const float* __restrict__ S, const int* __restrict__ ids, const int* __restrict__ tok, int N,
                       int t, float* q, long ldq, int* old) {
  const int b = blockIdx.x, lane = threadIdx.x;
  float* row = q + size_t(b) * ldq;
  if (lane < kTopK) {
    const int o = old[b * kTopK + lane];
    if (o >= 0) row[o] = -INFINITY;
  }
  __syncwarp();
  int prev = 0;
  if (t > 0) {
    const int* pid = ids + (size_t(b) * N + t - 1) * kTopK;
    const unsigned hit = __ballot_sync(0xffffffffu, lane < kTopK && pid[lane] == tok[b]);
    prev = hit ? __ffs(hit) - 1 : 0;
  }
  if (lane < kTopK) {
    const size_t bt = size_t(b) * N + t;
    const int id = ids[bt * kTopK + lane];
    row[id] = S[(bt * kTopK + prev) * kTopK + lane];
    old[b * kTopK + lane] = id;
  }
}

__global__ void k_silu(const bf16* __restrict__ gu, int I, bf16* __restrict__ o) {
  const int m = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < I; i += gridDim.x * blockDim.x) {
    const float x = b2f(gu[size_t(m) * 2 * I + i]);
    const float sl = bfr(__fdiv_rn(x, __fadd_rn(1.f, expf(-x))));
    o[size_t(m) * I + i] = f2b(__fmul_rn(sl, b2f(gu[size_t(m) * 2 * I + I + i])));
  }
}

__global__ void k_fill(float* q, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    q[i] = -INFINITY;
}

}  // namespace

void aux_mean(const bf16* R, int n, int l, bf16* aux, cudaStream_t s) {
  if (n <= 0) return;
  k_aux<<<n, 512, 0, s>>>(R, l, aux);
  CUDA_CHECK(cudaGetLastError());
}

void conv2(const bf16* x, const bf16* coef, int side, const bf16* base, int M, int R, bf16* y, cudaStream_t s) {
  if (M <= 0) return;
  k_conv2<<<dim3(M, kH / 2048), 256, 0, s>>>(x, coef, side, base, R, y);
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope(bf16* x, long ld, int M, int nl, long lstride, int h0, int nh, const bf16* w, const int* pos,
                  cudaStream_t s) {
  if (M <= 0) return;
  inv_init();
  k_qknr<<<dim3(M, nl), 32 * nh, 0, s>>>(x, ld, lstride, h0, nh, w, pos, pos ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void ring_store(const bf16* k, const bf16* v, long ld, int M, const int* slot, const int* pos, uint8_t* base,
                long long stride, cudaStream_t s) {
  if (M <= 0) return;
  k_ring<<<M, 128, 0, s>>>(k, v, ld, slot, pos, base, stride);
  CUDA_CHECK(cudaGetLastError());
}

size_t block_attn_ws_bytes(int B, int R) {
  (void)R;
  return size_t(B) * kKvh * kMaxChunks * kQN * kWsE * 4;
}

void block_attn(const bf16* q, long ldq, const int* p0, const int* slot, int B, int R, const uint8_t* base,
                long long stride, float* ws, bf16* o, cudaStream_t s) {
  if (B <= 0) return;
  if (R < 1 || R > kMaxRows) qlog::fail("dflash", "block_attn: %d rows a sequence", R);
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kAttnSmem)));
    attr = true;
  }
  k_attn<<<dim3(kMaxChunks, kKvh, B), 128, kAttnSmem, s>>>(q, ldq, p0, slot, R, base, stride, ws);
  CUDA_CHECK(cudaGetLastError());
  k_attn_merge<<<dim3(B * R, kQh), 128, 0, s>>>(p0, R, ws, o);
  CUDA_CHECK(cudaGetLastError());
}

void cand_pack(const void* rec, int R, void* out16, cudaStream_t s) {
  if (R <= 0) return;
  k_cand_pack<<<(R * kTopK + 127) / 128, 128, 0, s>>>(static_cast<const SC*>(rec), R, static_cast<SC*>(out16));
  CUDA_CHECK(cudaGetLastError());
}

void cand_merge(const void* both, int R, int* ids, float* x, cudaStream_t s) {
  if (R <= 0) return;
  k_cand_merge<<<(R + 63) / 64, 64, 0, s>>>(static_cast<const SC*>(both), R, ids, x);
  CUDA_CHECK(cudaGetLastError());
}

void edges(const bf16* pred, const bf16* succ, const int* ids, const float* x, const bf16* hp, const int* anchor,
           int B, int N, float* S, cudaStream_t s) {
  if (B <= 0 || N <= 0) return;
  k_edges<<<B * N, 256, 0, s>>>(pred, succ, ids, x, hp, anchor, N, S);
  CUDA_CHECK(cudaGetLastError());
}

void walk_row(const float* S, const int* ids, const int* tok, int B, int N, int t, float* q, long ldq, int* old,
              cudaStream_t s) {
  if (B <= 0) return;
  k_walk<<<B, 32, 0, s>>>(S, ids, tok, N, t, q, ldq, old);
  CUDA_CHECK(cudaGetLastError());
}

void silu_rows(const bf16* gu, int M, int I, bf16* out, cudaStream_t s) {
  if (M <= 0) return;
  k_silu<<<dim3((I + 255) / 256, M), 256, 0, s>>>(gu, I, out);
  CUDA_CHECK(cudaGetLastError());
}

void fill_ninf(float* q, size_t n, cudaStream_t s) {
  if (!n) return;
  k_fill<<<int(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, s>>>(q, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace glm53f::dfl
