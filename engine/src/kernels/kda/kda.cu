// kda.cu — KDA core (math, regimes and contracts: kda.h).
//
// dec (decode / mid, kda_dec_kernel): grid (32 heads × 2, B), cluster 2 = the two 64-row V-halves of one head. Each CTA
// cp.asyncs its constants (conv taps, dt_bias, norm weight) before griddepcontrol.wait, then the rows' inputs (conv
// window of the head's q|k channels and its own v rows, g, z, β), then streams its S slice [64,128] fp32 into
// registers. Per on-chip chunk of ≤ 8 rows: conv + silu, e^g per key channel, β, l2norm → delta rule per row with S in
// registers → bf16 o → gated RMSNorm (Σo² of the head summed over the two CTAs through DSMEM, fixed order) → core.
// From Qwen Plus gdn.cu (P005 base kernel + P020 fused commit), the scalar gate replaced by KDA's per-channel decay.
// Conv state race: q|k channels are shared by the cluster; every CTA has its copy of the old state before the first
// cluster barrier, cluster rank 0 writes the new q|k state after it; v channels have one owner.
// prefill (kda_pre_kernel): grid (32 heads, B), 8 warps, tiles of 16 rows in order: conv + prepare (q̃ k̃ k⁻ k_r, λ_c,
// L, (I+L)⁻¹, M_qk) → chain (MMA m16n8k16 bf16, S [128,128] fp32 as accumulator fragments, 16 v rows a warp) →
// gated RMSNorm → core; the next tile's inputs are prefetched by cp.async while the current one runs.
// P660 / P661 (kda_pre_ws_kernel): the same arithmetic with 16 warps, the chain warps fed a tile ahead by prep warps;
// P662 (kda_pre_ws3_kernel): the same with the prep side cut to conv | gate (+ l2 sums) and operands, the chain warps
// taking L, M_qk, the inverse and the norm (the inverse of tile c beside the conv of tile c+1).
#include "kernels/kda/kda.h"

#include <cooperative_groups.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/misc/p380_pdl.cuh"

namespace cg = cooperative_groups;

namespace glm53f {
namespace {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kQScale = 0.08838834764831845f;  // 128^-½
constexpr size_t kSBytes = size_t(kKdaH) * kKdaD * kKdaD * sizeof(float);  // 2 MiB
constexpr size_t kConvBytes = size_t(3) * kKdaQKV * sizeof(bf16);          // 72 KiB
constexpr size_t kRecF = kKdaRecRowBytes / 4, kRecX = kKdaRecRowBytes / 2;  // row record stride in floats / bf16

// ---- device helpers ----------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// log2 of the per-channel decay: −5 · sigmoid(exp(A_log) · (g + dt_bias)) · log2(e)
__device__ __forceinline__ float gate_g2(float g, float dtb, float expA) {
  return kKdaLowerBound * sigm(expA * (g + dtb)) * kLog2e;
}
// conv1d (4 taps, fma chain in tap order, fp32) + silu, rounded to bf16 (the official conv output dtype)
__device__ __forceinline__ float conv_silu(float x0, float x1, float x2, float x3, const float4& w) {
  float acc = x0 * w.x;
  acc = fmaf(x1, w.y, acc);
  acc = fmaf(x2, w.z, acc);
  acc = fmaf(x3, w.w, acc);
  return bfr(acc / (1.f + __expf(-acc)));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);  // identical result in every lane
  return v;
}
__device__ __forceinline__ float row_sum8(float v) {  // over the 8 lanes of a row group, same result in each
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}
__device__ __forceinline__ float4 bf4(const bf16* p) {  // 4 consecutive bf16 (8-B aligned) → float4
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x), b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
  return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {  // async 16-B global → smem (L2 only)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// split cluster barrier (all threads, converged): arrive has release semantics unless relaxed; wait is acquire
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ float beta_of(uint32_t word, int h) {  // head h's raw β from the 4-B word holding it
  const uint16_t u = (h & 1) ? uint16_t(word >> 16) : uint16_t(word & 0xffffu);
  return sigm(__bfloat162float(__ushort_as_bfloat16(u)));
}

// More rows than a record holds: `say` threads print, every thread traps (not inlined: nothing live across the call).
[[noreturn]] __device__ __noinline__ void rec_overflow(const char* fn, int seq, int rows, bool say) {
  if (say) printf("[kda] %s: sequence %d: %d rows > record capacity %d\n", fn, seq, rows, kKdaRecRows);
  __trap();
}

// ================================================= dec (decode / mid) =============================================
constexpr int kNC = 2, kR = kKdaD / kNC;   // CTAs per head, v rows per CTA
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kTC = 8;                     // rows per on-chip chunk
constexpr int kCH = 2 * kKdaD + kR;        // conv channels per CTA: q | k of the head, own v rows
constexpr int kRW = kR / kWarps, kRM = kRW / 4;  // rows per warp, per lane
static_assert(kRW % 4 == 0 && kR % 8 == 0, "split");

struct __align__(16) DecSmem {
  bf16 xs[kTC + 3][kCH];      // pre-conv x(t0−3 … t0+n−1) of the CTA's channels (q | k | own v rows)
  bf16 gs[kTC][kKdaD];        // raw g of the head
  bf16 zs[kTC][kR];           // z of own v rows
  bf16 os[kTC][kR];           // bf16 o of own v rows
  float qs[kTC][kKdaD], ks[kTC][kKdaD], egs[kTC][kKdaD];  // q̂·128^-½, k̂, e^g
  float vs[kTC][kR];          // v (conv output) of own rows
  float dls[kTC][kR];         // δ of own rows (verify record; pending rows staged here first)
  float kp[kTC][kKdaD], ep[kTC][kKdaD];  // pending rows: k̂, e^g
  float4 cws[kCH];            // conv taps
  float dtb[kKdaD];           // dt_bias of the head
  bf16 nw[kR];                // norm weight of own rows
  uint32_t bw[kTC];           // raw β words
  float beta[kTC], part[kTC], rstd[kTC];
};

// SPEC (kda_verify): same arithmetic and outputs, S and the conv state are not stored; the record of sequence b gets per
// row e^g, δ, k̂ and the pre-conv x. PEND (with SPEC): the pending rows 0 … np−1 of pend[b] are applied first — the
// conv window of the new rows comes from (old conv ‖ pending x rows), stored as the committed conv state after the first
// cluster barrier; S is replayed in registers before the delta rule (kda_commit_kernel's arithmetic: S ← fma(δ, k̂,
// S·e^g), row after row) and stored at once. In place (pend[b] == recs[b]) is safe: every pending value a CTA reads is
// shared at most within its cluster (δ: own rows; k̂, e^g, q|k x: the head's cluster; v x: own rows), all of it lands in
// smem before the first cluster barrier, and every record store comes after it.
template <bool SPEC, bool PEND>
__global__ void __launch_bounds__(kThreads, 2)
    kda_dec_kernel(KdaW w, KdaIn in, bf16* __restrict__ core, bf16* __restrict__ o_tap,
                   KdaState* const* __restrict__ states, const int* __restrict__ seq_start,
                   KdaRec* const* __restrict__ recs, KdaRec* const* __restrict__ pend, const int* __restrict__ npend) {
  static_assert(SPEC || !PEND, "PEND needs SPEC");
  extern __shared__ __align__(16) unsigned char dec_raw[];
  DecSmem& sm = *reinterpret_cast<DecSmem*>(dec_raw);
  cg::cluster_group cl = cg::this_cluster();
  const int cr = int(cl.block_rank()), h = blockIdx.x / kNC, v0 = cr * kR, b = blockIdx.y;
  const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  auto chan = [&](int c) {  // local conv channel → channel of the rank's q|k|v (8-aligned groups stay contiguous)
    return c < kKdaD ? h * kKdaD + c : c < 2 * kKdaD ? kKdaP + h * kKdaD + (c - kKdaD)
                                                     : 2 * kKdaP + h * kKdaD + v0 + (c - 2 * kKdaD);
  };
  // constants first (no step kernel writes them): requested before griddepcontrol.wait
  for (int i = tid; i < kCH + kKdaD / 4 + kR / 8; i += kThreads) {
    if (i < kCH) cp16(&sm.cws[i], w.conv_w + size_t(chan(i)) * 4);
    else if (i < kCH + kKdaD / 4) cp16(&sm.dtb[(i - kCH) * 4], w.dt_bias + h * kKdaD + (i - kCH) * 4);
    else cp16(&sm.nw[(i - kCH - kKdaD / 4) * 8], w.norm_w + v0 + (i - kCH - kKdaD / 4) * 8);
  }
  cp_commit();
  const float expA = __ldg(w.expA + h);
  pdl_launch();
  pdl_wait();
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) {  // uniform over the cluster: no barrier is reached
    cp_wait<0>();
    return;
  }
  if (SPEC && T > kKdaRecRows) rec_overflow("kda_verify", b, T, tid == 0 && cr == 0 && h == 0);
  const KdaState st = *states[b];
  KdaRec rc;
  if constexpr (SPEC) rc = *recs[b];
  int np = 0;  // PEND: pending rows of sequence b (≤ 0: none)
  KdaRec pr;
  if constexpr (PEND) {
    np = max(npend[b], 0);
    if (np > kKdaRecRows) rec_overflow("kda_commit", b, np, tid == 0 && cr == 0 && h == 0);
    if (np) pr = *pend[b];
  }
  auto fetch = [&](int t0, int n) {
    constexpr int XC = kCH / 8, GC = kKdaD / 8, ZC = kR / 8;
    const int nx = (n + 3) * XC, ng = n * GC, nz = n * ZC;
    for (int i = tid; i < nx + ng + nz + n; i += kThreads) {
      if (i < nx) {
        const int r = i / XC, c = (i % XC) * 8, t = t0 - 3 + r;
        const bf16* x;
        if (t >= 0) {
          x = in.qkv + size_t(row0 + t) * in.ld_qkv;
        } else if constexpr (PEND) {  // committed conv state = (old conv ‖ pending x) rows np … np+2
          const int k = 3 + t + np;
          x = k < 3 ? st.conv + size_t(k) * kKdaQKV : pr.x + size_t(k - 3) * kRecX;
        } else {
          x = st.conv + size_t(3 + t) * kKdaQKV;
        }
        cp16(&sm.xs[r][c], x + chan(c));
      } else if (i < nx + ng) {
        const int j = i - nx, r = j / GC, c = (j % GC) * 8;
        cp16(&sm.gs[r][c], in.g + size_t(row0 + t0 + r) * in.ld_g + h * kKdaD + c);
      } else if (i < nx + ng + nz) {
        const int j = i - nx - ng, r = j / ZC, c = (j % ZC) * 8;
        cp16(&sm.zs[r][c], in.z + size_t(row0 + t0 + r) * in.ld_z + h * kKdaD + v0 + c);
      } else {
        const int r = i - nx - ng - nz;
        cp4(&sm.bw[r], in.beta + size_t(row0 + t0 + r) * in.ld_beta + (h & ~1));
      }
    }
    cp_commit();
  };
  auto fetch_pend = [&](int t1, int n) {  // pending rows t1 … t1+n−1: δ of own rows, k̂ and e^g of the head
    constexpr int DC = kR / 4, KC = kKdaD / 4, PC = DC + 2 * KC;
    for (int i = tid; i < n * PC; i += kThreads) {
      const int t = i / PC, c = i % PC;
      const size_t at = size_t(t1 + t) * kRecF + h * kKdaD;
      if (c < DC) cp16(&sm.dls[t][c * 4], pr.dl + at + v0 + c * 4);
      else if (c < DC + KC) cp16(&sm.kp[t][(c - DC) * 4], pr.k + at + (c - DC) * 4);
      else cp16(&sm.ep[t][(c - DC - KC) * 4], pr.eg + at + (c - DC - KC) * 4);
    }
    cp_commit();
  };
  fetch(0, min(kTC, T));
  if (PEND && np) fetch_pend(0, min(kTC, np));
  cp_wait<0>();  // inputs land before the S stream starts (issued alongside, they would arrive only after it)
  __syncthreads();

  // S in registers: warp wp owns rows v0 + wp·8 + [0, 8); lane (g = lane/8, p = lane%8) holds rows g + 4m (m < 2) at
  // float4 columns p + 8j (j < 4) — every load / store instruction covers whole 128-B lines, a row reduces over 8 lanes.
  const int g = lane >> 3, p = lane & 7;
  float* Sg = st.S + (size_t(h) * kKdaD + v0 + wp * kRW + g) * kKdaD + p * 4;
  float4 S[kRM][4];
#pragma unroll
  for (int m = 0; m < kRM; m++)
#pragma unroll
    for (int j = 0; j < 4; j++) S[m][j] = __ldcs(reinterpret_cast<const float4*>(Sg + m * 512 + j * 32));

  for (int t0 = 0; t0 < T; t0 += kTC) {
    const int n = min(kTC, T - t0);
    if (t0) {
      fetch(t0, n);
      cp_wait<0>();
      __syncthreads();
    }
    for (int c = tid; c < kCH; c += kThreads) {  // conv1d + silu
      const float4 wc = sm.cws[c];
      float x0 = bf(sm.xs[0][c]), x1 = bf(sm.xs[1][c]), x2 = bf(sm.xs[2][c]);
      for (int i = 0; i < n; i++) {
        const float x3 = bf(sm.xs[3 + i][c]);
        const float y = conv_silu(x0, x1, x2, x3, wc);
        if (c < kKdaD) sm.qs[i][c] = y;
        else if (c < 2 * kKdaD) sm.ks[i][c - kKdaD] = y;
        else sm.vs[i][c - 2 * kKdaD] = y;
        x0 = x1, x1 = x2, x2 = x3;
      }
    }
    for (int e = tid; e < n * kKdaD; e += kThreads) {  // e^g per key channel
      const int i = e / kKdaD, c = e % kKdaD;
      sm.egs[i][c] = ex2(gate_g2(bf(sm.gs[i][c]), sm.dtb[c], expA));
    }
    if (tid < n) sm.beta[tid] = beta_of(sm.bw[tid], h);
    __syncthreads();
    for (int i = wp; i < n; i += kWarps) {  // l2norm (eps inside rsqrt), q·128^-½
      float4 q = reinterpret_cast<float4*>(sm.qs[i])[lane], k = reinterpret_cast<float4*>(sm.ks[i])[lane];
      const float rq = rsqrtf(warp_sum(dot4(q, q)) + kKdaL2Eps), rk = rsqrtf(warp_sum(dot4(k, k)) + kKdaL2Eps);
      q.x = q.x * rq * kQScale, q.y = q.y * rq * kQScale, q.z = q.z * rq * kQScale, q.w = q.w * rq * kQScale;
      k.x *= rk, k.y *= rk, k.z *= rk, k.w *= rk;
      reinterpret_cast<float4*>(sm.qs[i])[lane] = q;
      reinterpret_cast<float4*>(sm.ks[i])[lane] = k;
    }
    __syncthreads();
    if constexpr (PEND) {
      if (t0 == 0 && np) {  // pending commit: kda_commit_kernel's replay (S·e^g rounded, then the fma), S stored
        for (int t1 = 0; t1 < np; t1 += kTC) {
          const int nn = min(kTC, np - t1);
          if (t1) {
            __syncthreads();
            fetch_pend(t1, nn);
            cp_wait<0>();
            __syncthreads();
          }
          for (int t = 0; t < nn; t++) {
            float4 kk[4], ee[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
              kk[j] = reinterpret_cast<const float4*>(sm.kp[t])[p + 8 * j];
              ee[j] = reinterpret_cast<const float4*>(sm.ep[t])[p + 8 * j];
            }
#pragma unroll
            for (int m = 0; m < kRM; m++) {
              const float dl = sm.dls[t][wp * kRW + g + 4 * m];
#pragma unroll
              for (int j = 0; j < 4; j++) {
                S[m][j].x = fmaf(dl, kk[j].x, __fmul_rn(S[m][j].x, ee[j].x));
                S[m][j].y = fmaf(dl, kk[j].y, __fmul_rn(S[m][j].y, ee[j].y));
                S[m][j].z = fmaf(dl, kk[j].z, __fmul_rn(S[m][j].z, ee[j].z));
                S[m][j].w = fmaf(dl, kk[j].w, __fmul_rn(S[m][j].w, ee[j].w));
              }
            }
          }
        }
#pragma unroll
        for (int m = 0; m < kRM; m++)
#pragma unroll
          for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
        __syncthreads();  // the delta rule below rewrites dls (δ of the new rows)
      }
    }
    // delta rule: S ← S·e^g (per key channel); δ = β(v − S k̂); S ← S + δ k̂ᵀ; o = S q̂
    for (int i = 0; i < n; i++) {
      float4 kk[4], qq[4], ee[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        kk[j] = reinterpret_cast<const float4*>(sm.ks[i])[p + 8 * j];
        qq[j] = reinterpret_cast<const float4*>(sm.qs[i])[p + 8 * j];
        ee[j] = reinterpret_cast<const float4*>(sm.egs[i])[p + 8 * j];
      }
      const float beta = sm.beta[i];
      float d[kRM];
#pragma unroll
      for (int m = 0; m < kRM; m++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          S[m][j].x = __fmul_rn(S[m][j].x, ee[j].x), S[m][j].y = __fmul_rn(S[m][j].y, ee[j].y);
          S[m][j].z = __fmul_rn(S[m][j].z, ee[j].z), S[m][j].w = __fmul_rn(S[m][j].w, ee[j].w);
        }
        d[m] = row_sum8((dot4(S[m][0], kk[0]) + dot4(S[m][1], kk[1])) + (dot4(S[m][2], kk[2]) + dot4(S[m][3], kk[3])));
      }
#pragma unroll
      for (int m = 0; m < kRM; m++) {
        const int r = wp * kRW + g + 4 * m;
        const float dl = (sm.vs[i][r] - d[m]) * beta;
        if (SPEC && p == 0) sm.dls[i][r] = dl;  // same value in the row's 8 lanes
#pragma unroll
        for (int j = 0; j < 4; j++) {
          S[m][j].x = fmaf(dl, kk[j].x, S[m][j].x), S[m][j].y = fmaf(dl, kk[j].y, S[m][j].y);
          S[m][j].z = fmaf(dl, kk[j].z, S[m][j].z), S[m][j].w = fmaf(dl, kk[j].w, S[m][j].w);
        }
        d[m] = row_sum8((dot4(S[m][0], qq[0]) + dot4(S[m][1], qq[1])) + (dot4(S[m][2], qq[2]) + dot4(S[m][3], qq[3])));
      }
      if (p == 0) {
#pragma unroll
        for (int m = 0; m < kRM; m++) sm.os[i][wp * kRW + g + 4 * m] = __float2bfloat16_rn(d[m]);
      }
    }
    __syncthreads();
    for (int i = wp; i < n; i += kWarps) {  // Σ bf16(o)² over this CTA's rows
      float s = 0.f;
      for (int r = lane; r < kR; r += 32) {
        const float o = bf(sm.os[i][r]);
        s = fmaf(o, o, s);
      }
      s = warp_sum(s);
      if (lane == 0) sm.part[i] = s;
    }
    // After this barrier the head's partial sums are visible and every CTA of the cluster holds the old conv state.
    // No global stores are in flight here (a release arrive would wait for them), so S is stored after it.
    cl_arrive(), cl_wait();
    if (tid < n) {
      float tot = 0.f;
#pragma unroll
      for (int j = 0; j < kNC; j++) tot += *cl.map_shared_rank(&sm.part[tid], j);
      sm.rstd[tid] = rsqrtf(tot / 128.f + kKdaNormEps);
    }
    cl_arrive_relaxed();  // done reading remote smem; matched by the wait at the end of the chunk
    __syncthreads();
    const bool last = t0 + n == T;
    if (!SPEC && last) {
#pragma unroll
      for (int m = 0; m < kRM; m++)
#pragma unroll
        for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
    }
    for (int e = tid; e < n * kR; e += kThreads) {  // gated RMSNorm: ((o·r)·w)·sigmoid(z)
      const int i = e / kR, r = e % kR;
      const size_t at = size_t(row0 + t0 + i) * kKdaP + h * kKdaD + v0 + r;
      const float o = bf(sm.os[i][r]);
      core[at] = __float2bfloat16_rn(o * sm.rstd[i] * bf(sm.nw[r]) * sigm(bf(sm.zs[i][r])));
      if (o_tap) o_tap[at] = sm.os[i][r];
    }
    if (!SPEC && last) {  // new conv state = x(T−3 … T−1) = xs rows n … n+2 (q|k by cluster rank 0, v rows by owner)
      for (int i = tid; i < 3 * (kCH / 8); i += kThreads) {
        const int s = i / (kCH / 8), c = (i % (kCH / 8)) * 8;
        if (c >= 2 * kKdaD || cr == 0)
          *reinterpret_cast<uint4*>(st.conv + size_t(s) * kKdaQKV + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[n + s][c]);
      }
    }
    if constexpr (PEND) {  // committed conv state = x(−3 … −1) = xs rows 0 … 2 of the first chunk, same owners
      if (t0 == 0 && np) {
        for (int i = tid; i < 3 * (kCH / 8); i += kThreads) {
          const int s = i / (kCH / 8), c = (i % (kCH / 8)) * 8;
          if (c >= 2 * kKdaD || cr == 0)
            *reinterpret_cast<uint4*>(st.conv + size_t(s) * kKdaQKV + chan(c)) =
                *reinterpret_cast<const uint4*>(&sm.xs[s][c]);
        }
      }
    }
    if constexpr (SPEC) {  // record rows t0 … t0+n−1: δ of own rows; k̂, e^g of the head and x of the q|k channels
      // (cluster rank 0); x of own v rows — each value written by one CTA
      for (int e = tid; e < n * (kR / 4); e += kThreads) {
        const int i = e / (kR / 4), c = (e % (kR / 4)) * 4;
        *reinterpret_cast<float4*>(rc.dl + size_t(t0 + i) * kRecF + h * kKdaD + v0 + c) =
            *reinterpret_cast<const float4*>(&sm.dls[i][c]);
      }
      if (cr == 0) {
        for (int e = tid; e < n * 64; e += kThreads) {
          const int i = e >> 6, c = e & 63;
          const size_t at = size_t(t0 + i) * kRecF + h * kKdaD;
          if (c < 32) reinterpret_cast<float4*>(rc.k + at)[c] = reinterpret_cast<const float4*>(sm.ks[i])[c];
          else reinterpret_cast<float4*>(rc.eg + at)[c - 32] = reinterpret_cast<const float4*>(sm.egs[i])[c - 32];
        }
      }
      for (int e = tid; e < n * (kCH / 8); e += kThreads) {
        const int i = e / (kCH / 8), c = (e % (kCH / 8)) * 8;
        if (c >= 2 * kKdaD || cr == 0)
          *reinterpret_cast<uint4*>(rc.x + size_t(t0 + i) * kRecX + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[3 + i][c]);
      }
    }
    if (!last) __syncthreads();  // smem reads of this chunk done before the next chunk overwrites it
    cl_wait();  // peers are done with this CTA's part[] before reuse / exit
  }
}

// kda_commit: grid (32 heads × 2, L·B), pair p = blockIdx.y. Block x: head x/2, V-half x%2 = S rows [64, 128] fp32;
// thread (warp wp, lane) holds rows wp + 8j (j < 8) at float4 column `lane`, so every load / store covers a whole 512-B
// row. The block stages e^g and k̂ of the head and δ of its rows for the n rows, then replays row after row
// S ← fma(δ_t[r], k̂_t[c], S·e^g_t[c]) — the dec kernel's two roundings in its order. Blocks x < 6 also shift the conv
// state, one 16-B column chunk a thread (all three rows read before any is written: in place). n ≤ 0: no memory touched.
constexpr int kCmRows = 64, kCmJ = kCmRows / kWarps;
__global__ void __launch_bounds__(kThreads) kda_commit_kernel(KdaState* const* __restrict__ states,
                                                              KdaRec* const* __restrict__ recs,
                                                              const int* __restrict__ nacc, int B) {
  __shared__ __align__(16) float egs[kKdaRecRows][kKdaD], kss[kKdaRecRows][kKdaD], dls[kKdaRecRows][kCmRows];
  const int pr = blockIdx.y, n = nacc[pr % B], tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  if (n <= 0) return;
  if (n > kKdaRecRows) rec_overflow("kda_commit", pr, n, tid == 0 && blockIdx.x == 0 && pr < B);
  const KdaState st = *states[pr];
  const KdaRec rc = *recs[pr];
  const int h = blockIdx.x >> 1, r0 = (blockIdx.x & 1) * kCmRows;
  float* Sg = st.S + (size_t(h) * kKdaD + r0 + wp) * kKdaD + lane * 4;
  float4 S[kCmJ];
#pragma unroll
  for (int j = 0; j < kCmJ; j++) S[j] = __ldcs(reinterpret_cast<const float4*>(Sg + j * kWarps * kKdaD));
  constexpr int DC = kCmRows / 4, RC = DC + 64;  // float4 per row: δ | k̂ | e^g
  for (int e = tid; e < n * RC; e += kThreads) {
    const int t = e / RC, c = e % RC;
    const size_t at = size_t(t) * kRecF + h * kKdaD;
    if (c < DC) reinterpret_cast<float4*>(dls[t])[c] = reinterpret_cast<const float4*>(rc.dl + at + r0)[c];
    else if (c < DC + 32) reinterpret_cast<float4*>(kss[t])[c - DC] = reinterpret_cast<const float4*>(rc.k + at)[c - DC];
    else reinterpret_cast<float4*>(egs[t])[c - DC - 32] = reinterpret_cast<const float4*>(rc.eg + at)[c - DC - 32];
  }
  if (blockIdx.x < 6) {
    const int c = (blockIdx.x * kThreads + tid) * 8;
    if (c < kKdaQKV) {
      uint4 x[3];
#pragma unroll
      for (int s = 0; s < 3; s++) {
        const bf16* src = s + n < 3 ? st.conv + size_t(s + n) * kKdaQKV : rc.x + size_t(s + n - 3) * kRecX;
        x[s] = *reinterpret_cast<const uint4*>(src + c);
      }
#pragma unroll
      for (int s = 0; s < 3; s++) *reinterpret_cast<uint4*>(st.conv + size_t(s) * kKdaQKV + c) = x[s];
    }
  }
  __syncthreads();
  for (int t = 0; t < n; t++) {
    const float4 k = reinterpret_cast<const float4*>(kss[t])[lane], e = reinterpret_cast<const float4*>(egs[t])[lane];
#pragma unroll
    for (int j = 0; j < kCmJ; j++) {
      const float dl = dls[t][wp + j * kWarps];
      S[j].x = fmaf(dl, k.x, __fmul_rn(S[j].x, e.x)), S[j].y = fmaf(dl, k.y, __fmul_rn(S[j].y, e.y));
      S[j].z = fmaf(dl, k.z, __fmul_rn(S[j].z, e.z)), S[j].w = fmaf(dl, k.w, __fmul_rn(S[j].w, e.w));
    }
  }
#pragma unroll
  for (int j = 0; j < kCmJ; j++) __stcs(reinterpret_cast<float4*>(Sg + j * kWarps * kKdaD), S[j]);
}

// state blobs: dst[i] ← src[i] (copy) or blobs[i] ← 0 (src == nullptr); grid (x, n), 16-B words
__global__ void __launch_bounds__(kThreads) kda_blob_kernel(void* const* __restrict__ dst,
                                                            const void* const* __restrict__ src, size_t words) {
  uint4* d = static_cast<uint4*>(dst[blockIdx.y]);
  const uint4* s = src ? static_cast<const uint4*>(src[blockIdx.y]) : nullptr;
  for (size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x; i < words; i += size_t(gridDim.x) * kThreads)
    d[i] = s ? s[i] : make_uint4(0, 0, 0, 0);
}

// ================================================= prefill (chunked) ===============================================
constexpr int kPT = kKdaTile;    // 16 rows a tile
constexpr int kPC = 3 * kKdaD;   // conv channels of the head (q | k | v)
constexpr int kPitch = 136;      // bf16 pitch of the [16][128] MMA operand tiles (272 B: ldmatrix conflict-free)
constexpr int kIP = 24;          // bf16 pitch of the [16][16] operand tiles (48 B)

struct __align__(16) PreSmem {
  bf16 xr[2][kPT][kPC];       // raw pre-conv rows of the tile (2 stages: current, next)
  bf16 gr[2][kPT][kKdaD];     // raw g
  bf16 zr[2][kPT][kKdaD];     // z
  uint32_t br[2][kPT];        // raw β words
  bf16 xt[3][kPC];            // conv window: raw rows t0−3 … t0−1 (thread c owns column c)
  float4 cw[kPC];             // conv taps
  float dtb[kKdaD];
  bf16 nw[kKdaD];
  union {
    struct {
      bf16 qb[kPT][kKdaD], kb[kPT][kKdaD];  // conv outputs q, k (bf16)
    } c;
    bf16 os[kPT][kPitch];                   // bf16 o of the tile (after the chain)
  } u1;
  bf16 vb[kPT][kPitch];       // conv output v
  union {
    float cum[kPT][kKdaD];    // Σ g2 inside the tile
    struct {
      float L[kPT][kPT], P[2][kPT][kPT], I[2][kPT][kPT];
    } n;
  } u2;
  bf16 qt[kPT][kPitch], kt[kPT][kPitch], ki[kPT][kPitch], kr[kPT][kPitch];  // q̃, k̃, k⁻, k_r
  bf16 invb[kPT][kIP], mqk[kPT][kIP];
  float lamc[kKdaD];
  float rq[kPT], rk[kPT], beta[kPT];
  float part[kWarps][kPT];   // Σo² partials of the warps' v rows
};

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {  // two bf16, lo in the low half
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One CTA = one head of one sequence; the tiles of the call in order. Fragment conventions (m16n8k16, g = lane/4,
// t = lane%4): C[r][c] at (g | g+8, 2t | 2t+1); a C pair of n8 tiles is the A operand of the next MMA (rows kept,
// k16 = the pair's columns) — S, v'ᵀ and uᵀ go from accumulator to operand in registers. ldmatrix lane address: matrix
// mi = lane/8, row lane%8.
__global__ void __launch_bounds__(kThreads, 1)
    kda_pre_kernel(KdaW w, KdaIn in, bf16* __restrict__ core, bf16* __restrict__ o_tap,
                   KdaState* const* __restrict__ states, const int* __restrict__ seq_start) {
  extern __shared__ __align__(16) unsigned char pre_raw[];
  PreSmem& sm = *reinterpret_cast<PreSmem*>(pre_raw);
  const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  auto chan = [&](int c) { return (c >> 7) * kKdaP + h * kKdaD + (c & 127); };  // head channel → q|k|v channel
  for (int i = tid; i < kPC + kKdaD / 4 + kKdaD / 8; i += kThreads) {  // constants before griddepcontrol.wait
    if (i < kPC) cp16(&sm.cw[i], w.conv_w + size_t(chan(i)) * 4);
    else if (i < kPC + kKdaD / 4) cp16(&sm.dtb[(i - kPC) * 4], w.dt_bias + h * kKdaD + (i - kPC) * 4);
    else cp16(&sm.nw[(i - kPC - kKdaD / 4) * 8], w.norm_w + (i - kPC - kKdaD / 4) * 8);
  }
  cp_commit();
  const float expA = __ldg(w.expA + h);
  pdl_launch();
  pdl_wait();
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) {
    cp_wait<0>();
    return;
  }
  const KdaState st = *states[b];
  const int ntile = (T + kPT - 1) / kPT;
  auto issue = [&](int c) {  // raw inputs of tile c into stage c & 1 (rows past the end are not read)
    const int s = c & 1, r0 = row0 + c * kPT, n = min(kPT, T - c * kPT);
    constexpr int XC = kPC / 8, GC = kKdaD / 8;
    for (int i = tid; i < n * (XC + 2 * GC + 1); i += kThreads) {
      const int r = i / (XC + 2 * GC + 1), k = i % (XC + 2 * GC + 1);
      const size_t row = size_t(r0 + r);
      if (k < XC) cp16(&sm.xr[s][r][k * 8], in.qkv + row * in.ld_qkv + chan(k * 8));
      else if (k < XC + GC) cp16(&sm.gr[s][r][(k - XC) * 8], in.g + row * in.ld_g + h * kKdaD + (k - XC) * 8);
      else if (k < XC + 2 * GC) cp16(&sm.zr[s][r][(k - XC - GC) * 8], in.z + row * in.ld_z + h * kKdaD + (k - XC - GC) * 8);
      else cp4(&sm.br[s][r], in.beta + row * in.ld_beta + (h & ~1));
    }
  };
  for (int i = tid; i < 3 * (kPC / 8); i += kThreads) {  // conv window of the first tile = the conv state
    const int r = i / (kPC / 8), c = (i % (kPC / 8)) * 8;
    cp16(&sm.xt[r][c], st.conv + size_t(r) * kKdaQKV + chan(c));
  }
  issue(0);
  cp_commit();

  // S [v][k] fp32 as C fragments: warp wp rows v = 16·wp + (g | g+8), tile j = k columns 8j … 8j+7
  const int g = lane >> 2, t4 = lane & 3, mi = lane >> 3, mr = lane & 7;
  const int vr = 16 * wp + g;
  float* Sb = st.S + size_t(h) * kKdaD * kKdaD;
  float S[16][4];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const float2 lo = *reinterpret_cast<const float2*>(Sb + size_t(vr) * kKdaD + 8 * j + 2 * t4);
    const float2 hi = *reinterpret_cast<const float2*>(Sb + size_t(vr + 8) * kKdaD + 8 * j + 2 * t4);
    S[j][0] = lo.x, S[j][1] = lo.y, S[j][2] = hi.x, S[j][3] = hi.y;
  }

  for (int c = 0; c < ntile; c++) {
    const int s = c & 1, n = min(kPT, T - c * kPT);
    if (c + 1 < ntile) {
      issue(c + 1);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    // A: conv1d + silu of the head's 384 channels as 768 independent (channel, 8-row half) items, rows ≥ n zero;
    // g2 of the 16 × 128 gate values (in place into cum, summed in B)
    for (int it = tid; it < 2 * kPC; it += kThreads) {
      const int ch = it % kPC, i0 = (it / kPC) * 8;
      const float4 wc = sm.cw[ch];
      float x[11];  // raw rows i0 − 3 … i0 + 7
#pragma unroll
      for (int r = 0; r < 11; r++) {
        const int i = i0 - 3 + r;
        x[r] = i < 0 ? bf(sm.xt[3 + i][ch]) : i < n ? bf(sm.xr[s][i][ch]) : 0.f;
      }
      bf16 y[8];  // all 8 outputs first (independent chains), then the stores
#pragma unroll
      for (int q = 0; q < 8; q++)
        y[q] = __float2bfloat16_rn(i0 + q < n ? conv_silu(x[q], x[q + 1], x[q + 2], x[q + 3], wc) : 0.f);
      bf16* dst = ch < kKdaD ? &sm.u1.c.qb[i0][ch] : ch < 2 * kKdaD ? &sm.u1.c.kb[i0][ch - kKdaD] : &sm.vb[i0][ch - 2 * kKdaD];
      const int pitch = ch < 2 * kKdaD ? kKdaD : kPitch;
#pragma unroll
      for (int q = 0; q < 8; q++) dst[q * pitch] = y[q];
    }
#pragma unroll
    for (int e = tid; e < kPT * kKdaD; e += kThreads) {
      const int i = e >> 7, ch = e & 127;
      sm.u2.cum[i][ch] = i < n ? gate_g2(bf(sm.gr[s][i][ch]), sm.dtb[ch], expA) : 0.f;
    }
    __syncthreads();
    // B: in-tile cumulative sum of g2 per key channel and the next conv window (warps 0–3), l2 norms (warps 4–7), β
    if (tid < kKdaD) {
      float run = 0.f;
#pragma unroll
      for (int i = 0; i < kPT; i++) {
        run = run + sm.u2.cum[i][tid];
        sm.u2.cum[i][tid] = run;
      }
      if (tid < kPT) sm.beta[tid] = tid < n ? beta_of(sm.br[s][tid], h) : 0.f;
#pragma unroll
      for (int ch = tid; ch < kPC; ch += kKdaD) {  // window of the next tile = raw rows n − 3 … n − 1
        bf16 r[3];
#pragma unroll
        for (int j = 0; j < 3; j++) r[j] = n - 3 + j < 0 ? sm.xt[n + j][ch] : sm.xr[s][n - 3 + j][ch];
#pragma unroll
        for (int j = 0; j < 3; j++) sm.xt[j][ch] = r[j];
      }
    } else {
      for (int i = wp - 4; i < kPT; i += 4) {
        const float4 q = bf4(&sm.u1.c.qb[i][4 * lane]), k = bf4(&sm.u1.c.kb[i][4 * lane]);
        const float sq = warp_sum(dot4(q, q)), sk = warp_sum(dot4(k, k));
        if (lane == 0) sm.rq[i] = rsqrtf(sq + kKdaL2Eps), sm.rk[i] = rsqrtf(sk + kKdaL2Eps);
      }
    }
    __syncthreads();
    // C: decayed operands (one bf16 rounding each), λ_c
#pragma unroll
    for (int e = tid; e < kPT * kKdaD; e += kThreads) {
      const int i = e >> 7, ch = e & 127;
      const float qn = bf(sm.u1.c.qb[i][ch]) * sm.rq[i], kn = bf(sm.u1.c.kb[i][ch]) * sm.rk[i];
      const float cu = sm.u2.cum[i][ch], cC = sm.u2.cum[kPT - 1][ch];
      const float lam = ex2(cu), lami = ex2(-cu), lamr = ex2(cC - cu);
      sm.qt[i][ch] = __float2bfloat16_rn(qn * lam * kQScale);
      sm.kt[i][ch] = __float2bfloat16_rn(kn * lam);
      sm.ki[i][ch] = __float2bfloat16_rn(kn * lami);
      sm.kr[i][ch] = __float2bfloat16_rn(kn * lamr);
      if (i == 0) sm.lamc[ch] = ex2(cC);
    }
    __syncthreads();
    // D: L = β_i·(k̃_i·k⁻_j) (j < i) and M_qk = q̃_i·k⁻_j (j ≤ i) — warp 0 and warp 1, one MMA chain over k each
    if (wp < 2) {
      float acc[2][4] = {};
      const bf16(*A)[kPitch] = wp == 0 ? sm.kt : sm.qt;
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        uint32_t a[4], bb[4];
        ldsm4(a, &A[(mi & 1) * 8 + mr][16 * kk + (mi >> 1) * 8]);
        ldsm4(bb, &sm.ki[(mi >> 1) * 8 + mr][16 * kk + (mi & 1) * 8]);
        mma16816(acc[0], a, bb[0], bb[1]);
        mma16816(acc[1], a, bb[2], bb[3]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int i = g + (q >> 1) * 8, j = 8 * nt + 2 * t4 + (q & 1);
          if (wp == 0) sm.u2.n.L[i][j] = j < i ? sm.beta[i] * acc[nt][q] : 0.f;
          else sm.mqk[i][j] = __float2bfloat16_rn(j <= i ? acc[nt][q] : 0.f);
        }
    }
    __syncthreads();
    // E: (I + L)⁻¹ = (I − L)(I + L²)(I + L⁴)(I + L⁸), fp32: 4 rounds, two 16×16 products a round (one element each)
    {
      auto mm = [&](const float (*X)[kPT], const float (*Y)[kPT], int i, int j) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < kPT; k++) a = fmaf(X[i][k], Y[k][j], a);
        return a;
      };
      const int i = (tid >> 4) & 15, j = tid & 15;
      auto& N = sm.u2.n;
      N.I[0][i][j] = (i == j ? 1.f : 0.f) - N.L[i][j];
      N.P[0][i][j] = mm(N.L, N.L, i, j);
      __syncthreads();
      N.I[1][i][j] = N.I[0][i][j] + mm(N.I[0], N.P[0], i, j);
      N.P[1][i][j] = mm(N.P[0], N.P[0], i, j);
      __syncthreads();
      N.I[0][i][j] = N.I[1][i][j] + mm(N.I[1], N.P[1], i, j);
      N.P[0][i][j] = mm(N.P[1], N.P[1], i, j);
      __syncthreads();
      sm.invb[i][j] = __float2bfloat16_rn(N.I[0][i][j] + mm(N.I[0], N.P[0], i, j));
    }
    __syncthreads();
    // F: chain — Pᵀ = S̄·k̃ᵀ, oᵀ = S̄·q̃ᵀ; v'ᵀ = bf16((vᵀ − Pᵀ)·β); uᵀ = bf16(v'ᵀ·invᵀ); oᵀ += uᵀ·M_qkᵀ;
    // S ← S·λ_c + uᵀ·k_r
    {
      float pt[2][4] = {}, ot[2][4] = {};
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        const uint32_t a[4] = {pack2(S[2 * kk][0], S[2 * kk][1]), pack2(S[2 * kk][2], S[2 * kk][3]),
                               pack2(S[2 * kk + 1][0], S[2 * kk + 1][1]), pack2(S[2 * kk + 1][2], S[2 * kk + 1][3])};
        uint32_t bk[4], bq[4];
        ldsm4(bk, &sm.kt[(mi >> 1) * 8 + mr][16 * kk + (mi & 1) * 8]);
        ldsm4(bq, &sm.qt[(mi >> 1) * 8 + mr][16 * kk + (mi & 1) * 8]);
        mma16816(pt[0], a, bk[0], bk[1]);
        mma16816(pt[1], a, bk[2], bk[3]);
        mma16816(ot[0], a, bq[0], bq[1]);
        mma16816(ot[1], a, bq[2], bq[3]);
      }
      float vp[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int tok = 8 * nt + 2 * t4 + (q & 1), v = vr + (q >> 1) * 8;
          vp[nt][q] = (bf(sm.vb[tok][v]) - pt[nt][q]) * sm.beta[tok];
        }
      const uint32_t av[4] = {pack2(vp[0][0], vp[0][1]), pack2(vp[0][2], vp[0][3]), pack2(vp[1][0], vp[1][1]),
                              pack2(vp[1][2], vp[1][3])};
      float uu[2][4] = {};
      uint32_t bi[4], bm[4];
      ldsm4(bi, &sm.invb[(mi >> 1) * 8 + mr][(mi & 1) * 8]);
      mma16816(uu[0], av, bi[0], bi[1]);
      mma16816(uu[1], av, bi[2], bi[3]);
      const uint32_t au[4] = {pack2(uu[0][0], uu[0][1]), pack2(uu[0][2], uu[0][3]), pack2(uu[1][0], uu[1][1]),
                              pack2(uu[1][2], uu[1][3])};
      ldsm4(bm, &sm.mqk[(mi >> 1) * 8 + mr][(mi & 1) * 8]);
      mma16816(ot[0], au, bm[0], bm[1]);
      mma16816(ot[1], au, bm[2], bm[3]);
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int q = 0; q < 2; q++) {  // bf16 o; Σo² of the warp's 16 v rows per token (8 g lanes, fixed order)
          const int tok = 8 * nt + 2 * t4 + q;
          const bf16 lo = __float2bfloat16_rn(ot[nt][q]), hi = __float2bfloat16_rn(ot[nt][q + 2]);
          sm.u1.os[tok][vr] = lo, sm.u1.os[tok][vr + 8] = hi;
          float p2 = fmaf(bf(hi), bf(hi), bf(lo) * bf(lo));
          p2 += __shfl_xor_sync(0xffffffffu, p2, 4);
          p2 += __shfl_xor_sync(0xffffffffu, p2, 8);
          p2 += __shfl_xor_sync(0xffffffffu, p2, 16);
          if (g == 0) sm.part[wp][tok] = p2;
        }
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        uint32_t bk[4];
        ldsm4t(bk, &sm.kr[(mi & 1) * 8 + mr][16 * jj + (mi >> 1) * 8]);
#pragma unroll
        for (int jt = 0; jt < 2; jt++) {
          const int j = 2 * jj + jt, col = 8 * j + 2 * t4;
          const float l0 = sm.lamc[col], l1 = sm.lamc[col + 1];
          S[j][0] *= l0, S[j][1] *= l1, S[j][2] *= l0, S[j][3] *= l1;
          mma16816(S[j], au, bk[2 * jt], bk[2 * jt + 1]);
        }
      }
    }
    __syncthreads();
    // G: gated RMSNorm of the tile's rows → core (Σo² = the 8 warps' partials in warp order)
    {
      const int i = tid >> 4, c8 = (tid & 15) * 8;
      if (i < n) {
        const size_t at = size_t(row0 + c * kPT + i) * kKdaP + h * kKdaD + c8;
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kWarps; k++) tot += sm.part[k][i];
        const float r = rsqrtf(tot / 128.f + kKdaNormEps);
        alignas(16) bf16 ob[8];
#pragma unroll
        for (int q = 0; q < 8; q++)
          ob[q] = __float2bfloat16_rn(bf(sm.u1.os[i][c8 + q]) * r * bf(sm.nw[c8 + q]) * sigm(bf(sm.zr[s][i][c8 + q])));
        *reinterpret_cast<uint4*>(core + at) = *reinterpret_cast<const uint4*>(ob);
        if (o_tap) *reinterpret_cast<uint4*>(o_tap + at) = *reinterpret_cast<const uint4*>(&sm.u1.os[i][c8]);
      }
    }
    __syncthreads();  // this stage's inputs and the tile's smem are read before the next prefetch / tile reuses them
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    *reinterpret_cast<float2*>(Sb + size_t(vr) * kKdaD + 8 * j + 2 * t4) = make_float2(S[j][0], S[j][1]);
    *reinterpret_cast<float2*>(Sb + size_t(vr + 8) * kKdaD + 8 * j + 2 * t4) = make_float2(S[j][2], S[j][3]);
  }
  for (int ch = tid; ch < kPC; ch += kThreads)  // conv state = the raw rows of the window after the last tile
#pragma unroll
    for (int r = 0; r < 3; r++) st.conv[size_t(r) * kKdaQKV + chan(ch)] = sm.xt[r][ch];
}

// ================================================= prefill, warp-specialized (P660 kda_pf_ws, P661 kda_pf_ws2) ======
// kda_pre_kernel's arithmetic value for value (bitwise the base), the work of a tile split by role, one CTA (16 warps)
// per (head, sequence):
//   warps 0–7  chain: S [128,128] fp32 in MMA accumulator registers, warp w = v rows 16w … 16w+15 — the base's phase F
//              per tile on the tile's factor slot; bf16 o (into the slot's v rows, in place) and the Σo² partials
//   warps 8–15 prep (p = tid − 256), one tile ahead of the chain:
//              P1 conv + silu (planes q | k | v: a channel pair a thread, its conv window carried in registers) and the
//                 gate (plane g: a channel pair's g2 and in-tile cumulative sums); P2 l2 norms (rows of q and k), β;
//              P3 decayed operands q̃ k̃ k⁻ k_r, λ_c → slot; the inputs of tile c+2 requested (cp.async, 2 stages);
//              P4 L, M_qk (MMA, 2 warps) and (I + L)⁻¹ (4 rounds), meanwhile the other prep warps run the gated
//                 RMSNorm of the previous tile (its o and partials from its slot, z from registers) → core
// Handoffs by named barriers: READY[s] (prep arrive → chain sync), DONE[s] (chain arrive → norm warps sync), s = tile & 1.
// V 1 (P660): the inverse on prep warps 0–1, the norm on prep warps 2–7, β in P2, the next inputs requested in P3.
// V 2 (P661): the inverse on prep warps 0–3 (half the rows a warp, rounds of 128 threads), the norm on prep warps 4–7,
//   β in P1 (fast reciprocal), the next inputs requested at P2's start, and the conv / gate quotients computed for
//   every row before the row mask (V 1 masks the inline-asm reciprocal, which nvcc then branches around row by row).
// The IEEE divisions / reciprocals of silu and sigmoid are nvcc's fast paths written out (div_fast / rcp_fast) with the
// operator kept for operands outside their range — the same quotients without the slow-path calls that serialized the
// base's independent chains. Measured 11-30 (prefill T 4096, one sequence, cycle counters of one CTA a tile): base
// 19.5K (conv 8.1K, operands 2.3K, inverse 1.9K, chain 2.5K, norm 1.5K, …) → V 1 12.2K a tile on the prep side
// (P1 4.8K, P2 1.4K, P3 2.2K, P4 2.9K, wait 0.9K), the chain waiting 9.2K of it. µs per call (T 4096, floor 754):
// base 2375 · V 1 1602 · V 2 1419 — still the prep side's serial phases (32 of 48 SMs: a CTA a head).
constexpr int kWsThreads = 512;                         // warps 0–7 chain, 8–15 prep
constexpr int kBarPrep = 1, kBarInv = 2, kBarReady = 3, kBarDone = 5;  // named barriers (READY / DONE: + slot)

__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
// nvcc's IEEE `1.f / d` and `a / b` fast paths (MUFU.RCP + the FMA refinement in nvcc's order). rcp_ok is nvcc's own
// fast-path test (exponent field 1 … 252); div_ok is a conservative range (|a|, |b| in [2^-60, 2^61)) inside nvcc's.
__device__ __forceinline__ float rcp_approx(float d) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(d));
  return r;
}
__device__ __forceinline__ float rcp_fast(float d) {
  const float r = rcp_approx(d);
  return __fmaf_rn(r, -__fmaf_rn(d, r, -1.f), r);
}
__device__ __forceinline__ bool rcp_ok(float d) {
  return ((__float_as_uint(d) + 0x01800000u) & 0x7f800000u) > 0x01ffffffu;
}
__device__ __forceinline__ float div_fast(float a, float b) {
  const float r0 = rcp_approx(b);
  const float r1 = __fmaf_rn(r0, __fmaf_rn(-b, r0, 1.f), r0);
  const float q0 = __fmaf_rn(a, r1, 0.f);
  return __fmaf_rn(r1, __fmaf_rn(-b, q0, a), q0);
}
__device__ __forceinline__ bool div_ok(float a, float b) {
  return (((__float_as_uint(a) >> 23) & 0xffu) - 67u <= 120u) & (((__float_as_uint(b) >> 23) & 0xffu) - 67u <= 120u);
}
__device__ __forceinline__ float conv_acc(float x0, float x1, float x2, float x3, const float4& w) {  // conv_silu's
  float acc = x0 * w.x;
  acc = fmaf(x1, w.y, acc);
  acc = fmaf(x2, w.z, acc);
  return fmaf(x3, w.w, acc);
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) { return pack2(lo, hi); }
__device__ __forceinline__ float lo_bf(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_bf(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

struct __align__(16) WsSlot {  // one tile's factors (prep → chain); vb is overwritten with o by the chain (→ norm)
  bf16 qt[kPT][kPitch], kt[kPT][kPitch], kr[kPT][kPitch], vb[kPT][kPitch];
  bf16 invb[kPT][kIP], mqk[kPT][kIP];
  float lamc[kKdaD];
  float beta[kPT];
  float part[kWarps][kPT];
};
struct __align__(16) WsRaw {  // raw inputs of one tile (cp.async)
  bf16 xr[kPT][kPC];
  bf16 gr[kPT][kKdaD];
  uint32_t br[kPT];
};
struct __align__(16) WsSmem {
  WsSlot f[2];
  WsRaw r[2];
  union {
    float cum[kPT][kKdaD];   // P1 → P3
    float n[7][kPT][kPT];    // P4: L, P0, P1, P2, I0, I1, I2
  } a;
  bf16 qb[kPT][kKdaD], kb[kPT][kKdaD];  // conv outputs q, k (P1 → P3)
  bf16 ki[kPT][kPitch];                 // k⁻ (P3 → P4)
  float rq[kPT], rk[kPT];
  bf16 nw[kKdaD];
};

// R rows × C (2 | 4) columns of X·Y (16×16 fp32) at rows i0 + r, columns j0 …: each element a = fma(X[i][k], Y[k][j], a)
// from 0, k = 0 … 15 in order (the base's mm)
template <int R, int C>
__device__ __forceinline__ void mm_blk(const float (*X)[kPT], const float (*Y)[kPT], int i0, int j0, float (&a)[R][C]) {
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int c = 0; c < C; c++) a[r][c] = 0.f;
#pragma unroll
  for (int k4 = 0; k4 < 4; k4++) {
    float x[R][4];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const float4 v = *reinterpret_cast<const float4*>(&X[i0 + r][4 * k4]);
      x[r][0] = v.x, x[r][1] = v.y, x[r][2] = v.z, x[r][3] = v.w;
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      float y[C];
      if constexpr (C == 4) {
        const float4 v = *reinterpret_cast<const float4*>(&Y[4 * k4 + kk][j0]);
        y[0] = v.x, y[1] = v.y, y[2] = v.z, y[3] = v.w;
      } else {
        const float2 v = *reinterpret_cast<const float2*>(&Y[4 * k4 + kk][j0]);
        y[0] = v.x, y[1] = v.y;
      }
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int c = 0; c < C; c++) a[r][c] = fmaf(x[r][kk], y[c], a[r][c]);
    }
  }
}
__device__ __forceinline__ float beta_fast(uint32_t word, int h) {  // beta_of with the reciprocal's fast path
  const uint16_t u = (h & 1) ? uint16_t(word >> 16) : uint16_t(word & 0xffffu);
  const float x = __bfloat162float(__ushort_as_bfloat16(u));
  const float d = 1.f + __expf(-x);
  return rcp_ok(d) ? rcp_fast(d) : 1.f / d;
}

// ---- pieces shared by the warp-specialized variants -------------------------------------------------------------
// raw inputs of tile t into stage R (rows past the end are not read); p = prep thread 0 … 255
__device__ __forceinline__ void ws_issue(WsRaw& R, const KdaIn& in, int h, int row0, int T, int t, int p) {
  const int r0 = row0 + t * kPT, n = min(kPT, T - t * kPT);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int j = p + 256 * k, r = j >> 6, wc = j & 63;
    if (r < n) {
      const size_t row = size_t(r0 + r);
      if (wc < 48) cp16(&R.xr[r][wc * 8], in.qkv + row * in.ld_qkv + (wc >> 4) * kKdaP + h * kKdaD + (wc & 15) * 8);
      else cp16(&R.gr[r][(wc - 48) * 8], in.g + row * in.ld_g + h * kKdaD + (wc - 48) * 8);
    }
  }
  if (p < n) cp4(&R.br[p], in.beta + size_t(r0 + p) * in.ld_beta + (h & ~1));
}
// The base's phase F on slot F (warp wp = v rows 16wp … 16wp+15): Pᵀ = S̄·k̃ᵀ, oᵀ = S̄·q̃ᵀ; v'ᵀ = bf16((vᵀ − Pᵀ)·β);
// uᵀ = bf16(v'ᵀ·invᵀ); oᵀ += uᵀ·M_qkᵀ; bf16 o over the warp's own v of F.vb and its Σo² partials; S ← S·λ_c + uᵀ·k_r
__device__ __forceinline__ void ws_chain_tile(float (&S)[16][4], WsSlot& F, int wp, int lane) {
  const int g = lane >> 2, t4 = lane & 3, mi = lane >> 3, mr = lane & 7, vr = 16 * wp + g;
  float pt[2][4] = {}, ot[2][4] = {};
#pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    const uint32_t a[4] = {pack2(S[2 * kk][0], S[2 * kk][1]), pack2(S[2 * kk][2], S[2 * kk][3]),
                           pack2(S[2 * kk + 1][0], S[2 * kk + 1][1]), pack2(S[2 * kk + 1][2], S[2 * kk + 1][3])};
    uint32_t bk[4], bq[4];
    ldsm4(bk, &F.kt[(mi >> 1) * 8 + mr][16 * kk + (mi & 1) * 8]);
    ldsm4(bq, &F.qt[(mi >> 1) * 8 + mr][16 * kk + (mi & 1) * 8]);
    mma16816(pt[0], a, bk[0], bk[1]);
    mma16816(pt[1], a, bk[2], bk[3]);
    mma16816(ot[0], a, bq[0], bq[1]);
    mma16816(ot[1], a, bq[2], bq[3]);
  }
  float vp[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; nt++)
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int tok = 8 * nt + 2 * t4 + (q & 1), v = vr + (q >> 1) * 8;
      vp[nt][q] = (bf(F.vb[tok][v]) - pt[nt][q]) * F.beta[tok];
    }
  const uint32_t av[4] = {pack2(vp[0][0], vp[0][1]), pack2(vp[0][2], vp[0][3]), pack2(vp[1][0], vp[1][1]),
                          pack2(vp[1][2], vp[1][3])};
  float uu[2][4] = {};
  uint32_t bi[4], bm[4];
  ldsm4(bi, &F.invb[(mi >> 1) * 8 + mr][(mi & 1) * 8]);
  mma16816(uu[0], av, bi[0], bi[1]);
  mma16816(uu[1], av, bi[2], bi[3]);
  const uint32_t au[4] = {pack2(uu[0][0], uu[0][1]), pack2(uu[0][2], uu[0][3]), pack2(uu[1][0], uu[1][1]),
                          pack2(uu[1][2], uu[1][3])};
  ldsm4(bm, &F.mqk[(mi >> 1) * 8 + mr][(mi & 1) * 8]);
  mma16816(ot[0], au, bm[0], bm[1]);
  mma16816(ot[1], au, bm[2], bm[3]);
#pragma unroll
  for (int nt = 0; nt < 2; nt++)
#pragma unroll
    for (int q = 0; q < 2; q++) {  // bf16 o over this warp's own v of vb; Σo² of the warp's 16 v rows per token
      const int tok = 8 * nt + 2 * t4 + q;
      const bf16 lo = __float2bfloat16_rn(ot[nt][q]), hi = __float2bfloat16_rn(ot[nt][q + 2]);
      F.vb[tok][vr] = lo, F.vb[tok][vr + 8] = hi;
      float p2 = fmaf(bf(hi), bf(hi), bf(lo) * bf(lo));
      p2 += __shfl_xor_sync(0xffffffffu, p2, 4);
      p2 += __shfl_xor_sync(0xffffffffu, p2, 8);
      p2 += __shfl_xor_sync(0xffffffffu, p2, 16);
      if (g == 0) F.part[wp][tok] = p2;
    }
#pragma unroll
  for (int jj = 0; jj < 8; jj++) {
    uint32_t bk[4];
    ldsm4t(bk, &F.kr[(mi & 1) * 8 + mr][16 * jj + (mi >> 1) * 8]);
#pragma unroll
    for (int jt = 0; jt < 2; jt++) {
      const int j = 2 * jj + jt, col = 8 * j + 2 * t4;
      const float l0 = F.lamc[col], l1 = F.lamc[col + 1];
      S[j][0] *= l0, S[j][1] *= l1, S[j][2] *= l0, S[j][3] *= l1;
      mma16816(S[j], au, bk[2 * jt], bk[2 * jt + 1]);
    }
  }
}
using Row16 = float[kPT];  // a row of a 16 × 16 fp32 matrix
// L = β_i·(k̃_i·k⁻_j) (j < i) → L and I − L (w = 0); M_qk = bf16(q̃_i·k⁻_j) (j ≤ i) (w = 1): one MMA chain over k each
__device__ __forceinline__ void ws_lmqk(WsSlot& F, const bf16 (*ki)[kPitch], Row16* L, Row16* I0, int w, int lane) {
  const int g = lane >> 2, t4 = lane & 3, mi = lane >> 3, mr = lane & 7;
  float acc[2][4] = {};
  const bf16(*A)[kPitch] = w == 0 ? F.kt : F.qt;
#pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    uint32_t a[4], bb[4];
    ldsm4(a, &A[(mi & 1) * 8 + mr][16 * kk + (mi >> 1) * 8]);
    ldsm4(bb, &ki[(mi >> 1) * 8 + mr][16 * kk + (mi & 1) * 8]);
    mma16816(acc[0], a, bb[0], bb[1]);
    mma16816(acc[1], a, bb[2], bb[3]);
  }
#pragma unroll
  for (int nt = 0; nt < 2; nt++)
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int i = g + (q >> 1) * 8, j = 8 * nt + 2 * t4 + (q & 1);
      if (w == 0) {
        const float l = j < i ? F.beta[i] * acc[nt][q] : 0.f;
        L[i][j] = l;
        I0[i][j] = (i == j ? 1.f : 0.f) - l;
      } else {
        F.mqk[i][j] = __float2bfloat16_rn(j <= i ? acc[nt][q] : 0.f);
      }
    }
}
// (I + L)⁻¹ = (I − L)(I + L²)(I + L⁴)(I + L⁸) on 4 warps (w = 0 … 3, kBarInv of 128 threads; L, I0 = I − L given):
// rounds 1 and 4 a quarter of the rows a warp (1 × 2 a lane); rounds 2, 3 warps 0–1 the I products, warps 2–3 the
// powers (half the rows a warp, 1 × 4 a lane). The scratch matrices may alias where their lives do not overlap.
__device__ __forceinline__ void ws_inv4(Row16* L, Row16* P0, Row16* P1, Row16* P2, Row16* I0, Row16* I1, Row16* I2,
                                        WsSlot& F, int w, int lane) {
  Row16* const P[3] = {P0, P1, P2};
  Row16* const I[3] = {I0, I1, I2};
  const int iq = 4 * w + (lane >> 3), jq = 2 * (lane & 7);
  {  // P0 = L·L
    float a[1][2];
    mm_blk<1, 2>(L, L, iq, jq, a);
    *reinterpret_cast<float2*>(&P0[iq][jq]) = make_float2(a[0][0], a[0][1]);
  }
  nbar_sync(kBarInv, 128);
  const int ih = 8 * (w & 1) + (lane >> 2), jh = 4 * (lane & 3);
#pragma unroll
  for (int rd = 0; rd < 2; rd++) {  // I(r+1) = I(r) + I(r)·P(r) (warps 0–1); P(r+1) = P(r)·P(r) (warps 2–3)
    float a[1][4];
    if (w < 2) {
      mm_blk<1, 4>(I[rd], P[rd], ih, jh, a);
      const float4 x = *reinterpret_cast<const float4*>(&I[rd][ih][jh]);
      *reinterpret_cast<float4*>(&I[rd + 1][ih][jh]) =
          make_float4(x.x + a[0][0], x.y + a[0][1], x.z + a[0][2], x.w + a[0][3]);
    } else {
      mm_blk<1, 4>(P[rd], P[rd], ih, jh, a);
      *reinterpret_cast<float4*>(&P[rd + 1][ih][jh]) = make_float4(a[0][0], a[0][1], a[0][2], a[0][3]);
    }
    nbar_sync(kBarInv, 128);
  }
  {  // inverse = I2 + I2·P2 (bf16)
    float a[1][2];
    mm_blk<1, 2>(I2, P2, iq, jq, a);
    const float2 x = *reinterpret_cast<const float2*>(&I2[iq][jq]);
    *reinterpret_cast<uint32_t*>(&F.invb[iq][jq]) = pk2(x.x + a[0][0], x.y + a[0][1]);
  }
}
// gated RMSNorm of tile t by NT threads (gt = 0 … NT − 1; gt < 0: none): units gt, gt + NT of the tile's 256 (row
// u >> 4, columns (u & 15)·8 … +7); z of those units first (ws_zload, a phase ahead), o and the partials from slot F
template <int NT>
__device__ __forceinline__ void ws_zload(uint4 (&z)[2], const KdaIn& in, int h, int row0, int T, int t, int gt) {
  const int nu = gt < 0 ? 0 : gt + NT < 256 ? 2 : 1, n = min(kPT, T - t * kPT);
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int u = gt + NT * k, i = u >> 4, c8 = (u & 15) * 8;
    if (k < nu && i < n)
      z[k] = __ldcs(reinterpret_cast<const uint4*>(in.z + size_t(row0 + t * kPT + i) * in.ld_z + h * kKdaD + c8));
  }
}
template <int NT>
__device__ __forceinline__ void ws_norm(const WsSlot& F, const bf16* nw, const uint4 (&z)[2], int gt, int t, int row0,
                                        int T, int h, bf16* core, bf16* o_tap) {
  const int nu = gt < 0 ? 0 : gt + NT < 256 ? 2 : 1, n = min(kPT, T - t * kPT);
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int u = gt + NT * k, i = u >> 4, c8 = (u & 15) * 8;
    if (k < nu && i < n) {
      float tot = 0.f;
#pragma unroll
      for (int q = 0; q < kWarps; q++) tot += F.part[q][i];
      const float r = rsqrtf(tot / 128.f + kKdaNormEps);
      const uint4 ov = *reinterpret_cast<const uint4*>(&F.vb[i][c8]);
      const uint4 wv = *reinterpret_cast<const uint4*>(&nw[c8]);
      const uint32_t ou[4] = {ov.x, ov.y, ov.z, ov.w}, wu[4] = {wv.x, wv.y, wv.z, wv.w};
      const uint32_t zu[4] = {z[k].x, z[k].y, z[k].z, z[k].w};
      float sg[8];
      bool bad = false;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float d0 = 1.f + __expf(-lo_bf(zu[q])), d1 = 1.f + __expf(-hi_bf(zu[q]));
        bad |= !(rcp_ok(d0) & rcp_ok(d1));
        sg[2 * q] = rcp_fast(d0), sg[2 * q + 1] = rcp_fast(d1);
      }
      if (bad) {
#pragma unroll
        for (int q = 0; q < 4; q++) sg[2 * q] = sigm(lo_bf(zu[q])), sg[2 * q + 1] = sigm(hi_bf(zu[q]));
      }
      uint32_t res[4];
#pragma unroll
      for (int q = 0; q < 4; q++)
        res[q] = pk2(lo_bf(ou[q]) * r * lo_bf(wu[q]) * sg[2 * q], hi_bf(ou[q]) * r * hi_bf(wu[q]) * sg[2 * q + 1]);
      const size_t at = size_t(row0 + t * kPT + i) * kKdaP + h * kKdaD + c8;
      *reinterpret_cast<uint4*>(core + at) = make_uint4(res[0], res[1], res[2], res[3]);
      if (o_tap) *reinterpret_cast<uint4*>(o_tap + at) = ov;
    }
  }
}

template <int V>
__global__ void __launch_bounds__(kWsThreads, 1)
    kda_pre_ws_kernel(KdaW w, KdaIn in, bf16* __restrict__ core, bf16* __restrict__ o_tap,
                      KdaState* const* __restrict__ states, const int* __restrict__ seq_start) {
  constexpr int kNorm = V == 1 ? 192 : 128;  // norm threads: the prep warps from kNorm0 / 32 on
  constexpr int kNorm0 = 256 - kNorm, kInvW = V == 1 ? 2 : 4;  // the inverse warps: prep warps 0 … kInvW − 1
  extern __shared__ __align__(16) unsigned char ws_raw[];
  WsSmem& sm = *reinterpret_cast<WsSmem*>(ws_raw);
  const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const bool chain = tid < 256;
  const int p = tid - 256, pw = p >> 5;           // prep thread / warp (p < 0: chain)
  const int pl = chain ? 0 : p >> 6, m = p & 63;  // prep plane (0 q, 1 k, 2 v, 3 g) and channel pair 2m, 2m+1
  const int c0 = pl * kKdaD + 2 * m;              // local conv channel of the pair (planes 0–2)
  auto chan = [&](int c) { return (c >> 7) * kKdaP + h * kKdaD + (c & 127); };  // head channel → q|k|v channel
  // constants first (not written by the step's kernels)
  float4 wA = {}, wB = {};
  float2 dtp = {};
  if (!chain) {
    if (pl < 3) {
      wA = __ldg(reinterpret_cast<const float4*>(w.conv_w) + chan(c0));
      wB = __ldg(reinterpret_cast<const float4*>(w.conv_w) + chan(c0 + 1));
    } else {
      dtp = __ldg(reinterpret_cast<const float2*>(w.dt_bias + h * kKdaD) + m);
    }
    if (p < kKdaD / 8) reinterpret_cast<uint4*>(sm.nw)[p] = __ldg(reinterpret_cast<const uint4*>(w.norm_w) + p);
  }
  const float expA = __ldg(w.expA + h);
  pdl_launch();
  pdl_wait();
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) return;
  const KdaState st = *states[b];
  const int ntile = (T + kPT - 1) / kPT;

  if (chain) {
    // ============================== chain warps ==============================
    const int wp = tid >> 5, t4 = lane & 3, vr = 16 * wp + (lane >> 2);
    float* Sb = st.S + size_t(h) * kKdaD * kKdaD;
    float S[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const float2 lo = *reinterpret_cast<const float2*>(Sb + size_t(vr) * kKdaD + 8 * j + 2 * t4);
      const float2 hi = *reinterpret_cast<const float2*>(Sb + size_t(vr + 8) * kKdaD + 8 * j + 2 * t4);
      S[j][0] = lo.x, S[j][1] = lo.y, S[j][2] = hi.x, S[j][3] = hi.y;
    }
    for (int c = 0; c < ntile; c++) {
      WsSlot& F = sm.f[c & 1];
      nbar_sync(kBarReady + (c & 1), kWsThreads);
      ws_chain_tile(S, F, wp, lane);
      nbar_arrive(kBarDone + (c & 1), 256 + kNorm);
    }
#pragma unroll
    for (int j = 0; j < 16; j++) {
      *reinterpret_cast<float2*>(Sb + size_t(vr) * kKdaD + 8 * j + 2 * t4) = make_float2(S[j][0], S[j][1]);
      *reinterpret_cast<float2*>(Sb + size_t(vr + 8) * kKdaD + 8 * j + 2 * t4) = make_float2(S[j][2], S[j][3]);
    }
  } else {
    // ============================== prep warps ==============================
    auto issue = [&](int t) { ws_issue(sm.r[t & 1], in, h, row0, T, t, p); };
    // norm units of this thread (prep threads kNorm0 …): u = gt, gt + kNorm → row u >> 4, columns (u & 15)·8 … +7
    const int gt = p - kNorm0;
    uint4 zp[2] = {}, zn[2] = {};  // z of the previous tile (its norm), of this tile
    auto zload = [&](int t, uint4 (&z)[2]) { ws_zload<kNorm>(z, in, h, row0, T, t, gt); };
    auto norm = [&](int t, const uint4 (&z)[2]) {  // gated RMSNorm of tile t → core (and o_tap)
      ws_norm<kNorm>(sm.f[t & 1], sm.nw, z, gt, t, row0, T, h, core, o_tap);
    };
    // conv window (planes 0–2): raw rows −3, −2, −1 of the pair = the conv state
    float wa[3] = {}, wb[3] = {};
    if (pl < 3) {
#pragma unroll
      for (int r = 0; r < 3; r++) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(st.conv + size_t(r) * kKdaQKV + chan(c0));
        wa[r] = lo_bf(u), wb[r] = hi_bf(u);
      }
    }
    issue(0);
    cp_commit();
    if (ntile > 1) issue(1);
    cp_commit();
    for (int c = 0; c < ntile; c++) {
      const int s = c & 1, n = min(kPT, T - c * kPT);
      WsSlot& F = sm.f[s];
      const WsRaw& R = sm.r[s];
      zload(c, zn);
      cp_wait<1>();
      nbar_sync(kBarPrep, 256);  // tile c's inputs visible; the previous tile's scratch reads are done
      // ---- P1
      if (pl < 3) {  // conv + silu of channels c0, c0 + 1 (rows ≥ n: 0)
        float xa[kPT + 3], xb[kPT + 3];
#pragma unroll
        for (int r = 0; r < 3; r++) xa[r] = wa[r], xb[r] = wb[r];
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          const uint32_t u = i < n ? *reinterpret_cast<const uint32_t*>(&R.xr[i][c0]) : 0u;
          xa[3 + i] = lo_bf(u), xb[3 + i] = hi_bf(u);
        }
        bf16* dst = pl == 0 ? &sm.qb[0][2 * m] : pl == 1 ? &sm.kb[0][2 * m] : &F.vb[0][2 * m];
        const int pitch = pl < 2 ? kKdaD : kPitch;
        bool bad = false;
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          const float a0 = conv_acc(xa[i], xa[i + 1], xa[i + 2], xa[i + 3], wA);
          const float a1 = conv_acc(xb[i], xb[i + 1], xb[i + 2], xb[i + 3], wB);
          const float d0 = 1.f + __expf(-a0), d1 = 1.f + __expf(-a1);
          bad |= (i < n) & !(div_ok(a0, d0) & div_ok(a1, d1));
          if constexpr (V == 1) {
            *reinterpret_cast<uint32_t*>(dst + i * pitch) = i < n ? pk2(div_fast(a0, d0), div_fast(a1, d1)) : 0u;
          } else {
            const uint32_t y = pk2(div_fast(a0, d0), div_fast(a1, d1));
            *reinterpret_cast<uint32_t*>(dst + i * pitch) = i < n ? y : 0u;
          }
        }
        if (bad) {  // rare: the operator for every row (equal to the fast path wherever that held)
#pragma unroll
          for (int i = 0; i < kPT; i++) {
            const float y0 = conv_silu(xa[i], xa[i + 1], xa[i + 2], xa[i + 3], wA);
            const float y1 = conv_silu(xb[i], xb[i + 1], xb[i + 2], xb[i + 3], wB);
            *reinterpret_cast<uint32_t*>(dst + i * pitch) = i < n ? pk2(y0, y1) : 0u;
          }
        }
        if (n == kPT) {  // next window = raw rows n−3 … n−1
#pragma unroll
          for (int r = 0; r < 3; r++) wa[r] = xa[kPT + r], wb[r] = xb[kPT + r];
        } else {
#pragma unroll
          for (int q = 1; q < kPT; q++)
            if (q == n) {
#pragma unroll
              for (int r = 0; r < 3; r++) wa[r] = xa[q + r], wb[r] = xb[q + r];
            }
        }
        if (V == 2 && pl == 2 && m < kPT) F.beta[m] = m < n ? beta_fast(R.br[m], h) : 0.f;
      } else {  // gate: g2 of channels 2m, 2m+1 and their in-tile cumulative sums (rows ≥ n: g2 = 0)
        float ga[kPT], gb[kPT];
        bool bad = false;
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          const uint32_t u = i < n ? *reinterpret_cast<const uint32_t*>(&R.gr[i][2 * m]) : 0u;
          const float x0 = expA * (lo_bf(u) + dtp.x), x1 = expA * (hi_bf(u) + dtp.y);
          const float d0 = 1.f + __expf(-x0), d1 = 1.f + __expf(-x1);
          bad |= (i < n) & !(rcp_ok(d0) & rcp_ok(d1));
          if constexpr (V == 1) {
            ga[i] = i < n ? kKdaLowerBound * rcp_fast(d0) * kLog2e : 0.f;
            gb[i] = i < n ? kKdaLowerBound * rcp_fast(d1) * kLog2e : 0.f;
          } else {
            const float e0 = kKdaLowerBound * rcp_fast(d0) * kLog2e, e1 = kKdaLowerBound * rcp_fast(d1) * kLog2e;
            ga[i] = i < n ? e0 : 0.f;
            gb[i] = i < n ? e1 : 0.f;
          }
        }
        if (bad) {
#pragma unroll
          for (int i = 0; i < kPT; i++) {
            const uint32_t u = i < n ? *reinterpret_cast<const uint32_t*>(&R.gr[i][2 * m]) : 0u;
            ga[i] = i < n ? gate_g2(lo_bf(u), dtp.x, expA) : 0.f;
            gb[i] = i < n ? gate_g2(hi_bf(u), dtp.y, expA) : 0.f;
          }
        }
        float ra = 0.f, rb = 0.f;
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          ra = ra + ga[i], rb = rb + gb[i];
          *reinterpret_cast<float2*>(&sm.a.cum[i][2 * m]) = make_float2(ra, rb);
        }
      }
      nbar_sync(kBarPrep, 256);
      // ---- P2: (V 2: inputs of tile c+2 into stage s, free since P1) l2 norms (eps inside rsqrt) of rows pw, pw + 8
      // of q and k; (V 1) β
      if constexpr (V == 2) {
        if (c + 2 < ntile) issue(c + 2);
        cp_commit();
      }
#pragma unroll
      for (int i = pw; i < kPT; i += 8) {
        const float4 q = bf4(&sm.qb[i][4 * lane]), k = bf4(&sm.kb[i][4 * lane]);
        const float sq = warp_sum(dot4(q, q)), sk = warp_sum(dot4(k, k));
        if (lane == 0) sm.rq[i] = rsqrtf(sq + kKdaL2Eps), sm.rk[i] = rsqrtf(sk + kKdaL2Eps);
      }
      if constexpr (V == 1) {
        if (p < kPT) F.beta[p] = p < n ? beta_of(R.br[p], h) : 0.f;
      }
      nbar_sync(kBarPrep, 256);
      // ---- P3: (V 1: inputs of tile c+2, stage s is free) decayed operands (one bf16 rounding each), λ_c
      if constexpr (V == 1) {
        if (c + 2 < ntile) issue(c + 2);
        cp_commit();
      }
      {
        const float2 cC = *reinterpret_cast<const float2*>(&sm.a.cum[kPT - 1][2 * m]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int i = (p >> 6) + 4 * k;
          const uint32_t qq = *reinterpret_cast<const uint32_t*>(&sm.qb[i][2 * m]);
          const uint32_t kq = *reinterpret_cast<const uint32_t*>(&sm.kb[i][2 * m]);
          const float2 cu = *reinterpret_cast<const float2*>(&sm.a.cum[i][2 * m]);
          const float rqi = sm.rq[i], rki = sm.rk[i];
          const float qn0 = lo_bf(qq) * rqi, kn0 = lo_bf(kq) * rki, qn1 = hi_bf(qq) * rqi, kn1 = hi_bf(kq) * rki;
          const float lam0 = ex2(cu.x), lami0 = ex2(-cu.x), lamr0 = ex2(cC.x - cu.x);
          const float lam1 = ex2(cu.y), lami1 = ex2(-cu.y), lamr1 = ex2(cC.y - cu.y);
          *reinterpret_cast<uint32_t*>(&F.qt[i][2 * m]) = pk2(qn0 * lam0 * kQScale, qn1 * lam1 * kQScale);
          *reinterpret_cast<uint32_t*>(&F.kt[i][2 * m]) = pk2(kn0 * lam0, kn1 * lam1);
          *reinterpret_cast<uint32_t*>(&sm.ki[i][2 * m]) = pk2(kn0 * lami0, kn1 * lami1);
          *reinterpret_cast<uint32_t*>(&F.kr[i][2 * m]) = pk2(kn0 * lamr0, kn1 * lamr1);
        }
        if (p < 64) *reinterpret_cast<float2*>(&F.lamc[2 * m]) = make_float2(ex2(cC.x), ex2(cC.y));
      }
      nbar_sync(kBarPrep, 256);
      if (pw < kInvW) {
        // ---- P4: L = β_i·(k̃_i·k⁻_j) (j < i) and I − L (prep warp 0), M_qk (prep warp 1); then (I + L)⁻¹ =
        // (I − L)(I + L²)(I + L⁴)(I + L⁸) in 4 rounds of the inverse warps
        float(*N)[kPT][kPT] = sm.a.n;  // L, P0, P1, P2, I0, I1, I2
        if (pw < 2) ws_lmqk(F, sm.ki, N[0], N[4], pw, lane);
        nbar_sync(kBarInv, 32 * kInvW);
        if constexpr (V == 1) {
          {  // P0 = L·L, rows 8·pw … 8·pw + 7
            const int i0 = 8 * pw + (lane >> 2), j0 = 4 * (lane & 3);
            float a[1][4];
            mm_blk<1, 4>(N[0], N[0], i0, j0, a);
            *reinterpret_cast<float4*>(&N[1][i0][j0]) = make_float4(a[0][0], a[0][1], a[0][2], a[0][3]);
          }
          nbar_sync(kBarInv, 64);
          const int i0 = 2 * (lane >> 2), j0 = 4 * (lane & 3);
#pragma unroll
          for (int rd = 0; rd < 2; rd++) {  // warp 0: I(r+1) = I(r) + I(r)·P(r); warp 1: P(r+1) = P(r)·P(r)
            float a[2][4];
            if (pw == 0) {
              mm_blk<2, 4>(N[4 + rd], N[1 + rd], i0, j0, a);
#pragma unroll
              for (int r = 0; r < 2; r++) {
                const float4 x = *reinterpret_cast<const float4*>(&N[4 + rd][i0 + r][j0]);
                *reinterpret_cast<float4*>(&N[5 + rd][i0 + r][j0]) =
                    make_float4(x.x + a[r][0], x.y + a[r][1], x.z + a[r][2], x.w + a[r][3]);
              }
            } else {
              mm_blk<2, 4>(N[1 + rd], N[1 + rd], i0, j0, a);
#pragma unroll
              for (int r = 0; r < 2; r++)
                *reinterpret_cast<float4*>(&N[2 + rd][i0 + r][j0]) = make_float4(a[r][0], a[r][1], a[r][2], a[r][3]);
            }
            nbar_sync(kBarInv, 64);
          }
          {  // inverse = I2 + I2·P2 (bf16), rows 8·pw … 8·pw + 7
            const int i1 = 8 * pw + (lane >> 2);
            float a[1][4];
            mm_blk<1, 4>(N[6], N[3], i1, j0, a);
            const float4 x = *reinterpret_cast<const float4*>(&N[6][i1][j0]);
            *reinterpret_cast<uint2*>(&F.invb[i1][j0]) = make_uint2(pk2(x.x + a[0][0], x.y + a[0][1]),
                                                                    pk2(x.z + a[0][2], x.w + a[0][3]));
          }
        } else {
          ws_inv4(N[0], N[1], N[2], N[3], N[4], N[5], N[6], F, pw, lane);
        }
        nbar_arrive(kBarReady + s, kWsThreads);
      } else {
        nbar_arrive(kBarReady + s, kWsThreads);
        if (c > 0) {
          nbar_sync(kBarDone + ((c - 1) & 1), 256 + kNorm);
          norm(c - 1, zp);
        }
      }
#pragma unroll
      for (int k = 0; k < 2; k++) zp[k] = zn[k];
    }
    if (gt >= 0) {
      nbar_sync(kBarDone + ((ntile - 1) & 1), 256 + kNorm);
      norm(ntile - 1, zp);
    }
    if (pl < 3) {  // conv state = raw rows T−3 … T−1
#pragma unroll
      for (int r = 0; r < 3; r++)
        *reinterpret_cast<uint32_t*>(st.conv + size_t(r) * kKdaQKV + chan(c0)) = pk2(wa[r], wb[r]);
    }
  }
}

// ================================================= prefill, warp-specialized V 3 (P662 kda_pf_ws3) ==================
// P661's arithmetic (bitwise the base) with the prep side cut to two phases a tile; the rest runs on the chain warps,
// which idled ~75 % of a tile under P661:
//   prep (warps 8–15): P1 conv + silu | gate as P661, the q and k planes also summing the rows' Σx² for the l2 norms
//      (P661's P2 phase and barrier gone): the base's warp_sum tree over leaves of 4 channels (dot4 order; levels
//      xor 16, 8, 4, 2, then 1) with the leaves split by its last level — prep warps 2pl, 2pl+1 hold the even | odd
//      leaves (lane 2j + e: channel pair 4j + 2·half + e, leaf j's channels 2e, 2e+1), each warp runs levels 16 … 2 as
//      a reduce-scatter over its 16 rows (16 shuffles a thread), P3 adds the two halves (a + b = b + a) under the
//      rsqrt; P3 decayed operands → slot, then READY.
//   chain (warps 0–7), tile c: L, M_qk (warps 0–1) and (I + L)⁻¹ (warps 0–3, P661's rounds on 4 scratch matrices
//      aliased by liveness) beside the gated norm of tile c−1 (warps 4–7), then the chain.
// So the inverse of tile c runs beside P1 of tile c+1. Handoffs (named barriers): READY[s] prep → chain; FREE[s] the
// norm of tile c−2 done → the v plane overwrites slot s (P1 of tile c); KI L / M_qk of tile c done with k⁻ → P3 of
// tile c+1 writes it. Shared memory 96 KB. Measured 11-30 (prefill T 4096, one run): P661 1499 → 971 µs (floor 754).
constexpr int kBarChain = 5, kBarFree = 6, kBarKi = 8;  // V 3 (FREE: + slot); kBarPrep, kBarInv, kBarReady as above

struct __align__(16) Ws3Smem {
  WsSlot f[2];
  WsRaw r[2];
  float cum[kPT][kKdaD];                // P1 → P3
  bf16 qb[kPT][kKdaD], kb[kPT][kKdaD];  // conv outputs q, k (P1 → P3)
  bf16 ki[kPT][kPitch];                 // k⁻ (P3 → L / M_qk)
  float n[4][kPT][kPT];                 // inverse scratch: L | P1, P0 | P2, I0 | I2, I1
  float l2[2][2][kPT];                  // Σx² of the q | k rows over the even | odd leaves
  bf16 nw[kKdaD];
};

// this warp's half of a row's Σx² (q / k plane of P662's P1): y[i] = the lane's channel pair of row i (bf16 × 2). Lane
// 2j + e holds channels 2e, 2e+1 of leaf j; the leaf = the base's dot4 (lane 2j gives rows 8 … 15 of its pair to lane
// 2j + 1, which gives rows 0 … 7 of its pair back), then the base's levels xor 16, 8, 4, 2 (= j's bits 3 … 0, lane
// bits 4 … 1) keeping half the rows a level. Returns row 8e + ((lane >> 2) & 7)'s sum (lanes 4q + e, 4q + e + 2).
__device__ __forceinline__ float ws_l2_half(const uint32_t (&y)[kPT], int lane) {
  const bool e = lane & 1, b3 = lane & 16, b2 = lane & 8, b1 = lane & 4;
  float v[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const uint32_t o = __shfl_xor_sync(0xffffffffu, e ? y[r] : y[8 + r], 1);
    const uint32_t lo = e ? o : y[r], hi = e ? y[8 + r] : o;  // channels 4j, 4j+1 | 4j+2, 4j+3 of the row
    const float a0 = lo_bf(lo), a1 = hi_bf(lo), a2 = lo_bf(hi), a3 = hi_bf(hi);
    v[r] = fmaf(a3, a3, fmaf(a2, a2, fmaf(a1, a1, a0 * a0)));
  }
  float v4[4], v2[2];
#pragma unroll
  for (int k = 0; k < 4; k++) v4[k] = (b3 ? v[4 + k] : v[k]) + __shfl_xor_sync(0xffffffffu, b3 ? v[k] : v[4 + k], 16);
#pragma unroll
  for (int k = 0; k < 2; k++) v2[k] = (b2 ? v4[2 + k] : v4[k]) + __shfl_xor_sync(0xffffffffu, b2 ? v4[k] : v4[2 + k], 8);
  const float v1 = (b1 ? v2[1] : v2[0]) + __shfl_xor_sync(0xffffffffu, b1 ? v2[0] : v2[1], 4);
  return v1 + __shfl_xor_sync(0xffffffffu, v1, 2);
}

__global__ void __launch_bounds__(kWsThreads, 1)
    kda_pre_ws3_kernel(KdaW w, KdaIn in, bf16* __restrict__ core, bf16* __restrict__ o_tap,
                       KdaState* const* __restrict__ states, const int* __restrict__ seq_start) {
  extern __shared__ __align__(16) unsigned char ws3_raw[];
  Ws3Smem& sm = *reinterpret_cast<Ws3Smem*>(ws3_raw);
  const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const bool chain = tid < 256;
  const int p = tid - 256, pw = p >> 5;  // prep thread / warp (p < 0: chain)
  const int pl = chain ? 0 : p >> 6;     // prep plane (0 q, 1 k, 2 v, 3 g)
  // P1's channel pair 2m, 2m+1: planes q, k by leaf half (warp pw & 1), planes v, g in order
  const int m = pl < 2 ? 4 * (lane >> 1) + 2 * (pw & 1) + (lane & 1) : p & 63;
  const int c0 = pl * kKdaD + 2 * m;  // local conv channel of the pair (planes 0–2)
  auto chan = [&](int c) { return (c >> 7) * kKdaP + h * kKdaD + (c & 127); };  // head channel → q|k|v channel
  float4 wA = {}, wB = {};
  float2 dtp = {};
  if (!chain) {  // constants first (not written by the step's kernels)
    if (pl < 3) {
      wA = __ldg(reinterpret_cast<const float4*>(w.conv_w) + chan(c0));
      wB = __ldg(reinterpret_cast<const float4*>(w.conv_w) + chan(c0 + 1));
    } else {
      dtp = __ldg(reinterpret_cast<const float2*>(w.dt_bias + h * kKdaD) + m);
    }
    if (p < kKdaD / 8) reinterpret_cast<uint4*>(sm.nw)[p] = __ldg(reinterpret_cast<const uint4*>(w.norm_w) + p);
  }
  const float expA = __ldg(w.expA + h);
  pdl_launch();
  pdl_wait();
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) return;
  const KdaState st = *states[b];
  const int ntile = (T + kPT - 1) / kPT;

  if (chain) {
    // ============================== chain warps ==============================
    const int wp = tid >> 5, t4 = lane & 3, vr = 16 * wp + (lane >> 2), gt = tid - 128;  // gt: norm (warps 4–7)
    float* Sb = st.S + size_t(h) * kKdaD * kKdaD;
    float S[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const float2 lo = *reinterpret_cast<const float2*>(Sb + size_t(vr) * kKdaD + 8 * j + 2 * t4);
      const float2 hi = *reinterpret_cast<const float2*>(Sb + size_t(vr + 8) * kKdaD + 8 * j + 2 * t4);
      S[j][0] = lo.x, S[j][1] = lo.y, S[j][2] = hi.x, S[j][3] = hi.y;
    }
    uint4 zp[2] = {};  // z of the previous tile (its norm)
    for (int c = 0; c < ntile; c++) {
      WsSlot& F = sm.f[c & 1];
      nbar_sync(kBarReady + (c & 1), kWsThreads);
      if (wp < 4) {
        if (wp < 2) {
          ws_lmqk(F, sm.ki, sm.n[0], sm.n[2], wp, lane);
          if (c + 1 < ntile) nbar_arrive(kBarKi, 64 + 256);
        }
        nbar_sync(kBarInv, 128);
        ws_inv4(sm.n[0], sm.n[1], sm.n[0], sm.n[1], sm.n[2], sm.n[3], sm.n[2], F, wp, lane);
      } else if (c > 0) {
        ws_norm<128>(sm.f[(c - 1) & 1], sm.nw, zp, gt, c - 1, row0, T, h, core, o_tap);
        if (c + 1 < ntile) nbar_arrive(kBarFree + ((c + 1) & 1), 128 + 64);  // slot of tile c−1 → tile c+1
      }
      nbar_sync(kBarChain, 256);  // inverse and M_qk visible
      ws_chain_tile(S, F, wp, lane);
      if (wp >= 4) ws_zload<128>(zp, in, h, row0, T, c, gt);
    }
    nbar_sync(kBarChain, 256);  // the last tile's o and partials
    if (wp >= 4) ws_norm<128>(sm.f[(ntile - 1) & 1], sm.nw, zp, gt, ntile - 1, row0, T, h, core, o_tap);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      *reinterpret_cast<float2*>(Sb + size_t(vr) * kKdaD + 8 * j + 2 * t4) = make_float2(S[j][0], S[j][1]);
      *reinterpret_cast<float2*>(Sb + size_t(vr + 8) * kKdaD + 8 * j + 2 * t4) = make_float2(S[j][2], S[j][3]);
    }
  } else {
    // ============================== prep warps ==============================
    float wa[3] = {}, wb[3] = {};  // conv window (planes 0–2): raw rows −3, −2, −1 of the pair = the conv state
    if (pl < 3) {
#pragma unroll
      for (int r = 0; r < 3; r++) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(st.conv + size_t(r) * kKdaQKV + chan(c0));
        wa[r] = lo_bf(u), wb[r] = hi_bf(u);
      }
    }
    ws_issue(sm.r[0], in, h, row0, T, 0, p);
    cp_commit();
    if (ntile > 1) ws_issue(sm.r[1], in, h, row0, T, 1, p);
    cp_commit();
    for (int c = 0; c < ntile; c++) {
      const int s = c & 1, n = min(kPT, T - c * kPT);
      WsSlot& F = sm.f[s];
      const WsRaw& R = sm.r[s];
      cp_wait<1>();
      nbar_sync(kBarPrep, 256);  // tile c's inputs visible; P3 of the previous tile done with qb, kb, cum, l2
      // ---- P1
      if (pl < 3) {  // conv + silu of channels c0, c0 + 1 (rows ≥ n: 0)
        float xa[kPT + 3], xb[kPT + 3];
#pragma unroll
        for (int r = 0; r < 3; r++) xa[r] = wa[r], xb[r] = wb[r];
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          const uint32_t u = i < n ? *reinterpret_cast<const uint32_t*>(&R.xr[i][c0]) : 0u;
          xa[3 + i] = lo_bf(u), xb[3 + i] = hi_bf(u);
        }
        uint32_t y[kPT];
        bool bad = false;
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          const float a0 = conv_acc(xa[i], xa[i + 1], xa[i + 2], xa[i + 3], wA);
          const float a1 = conv_acc(xb[i], xb[i + 1], xb[i + 2], xb[i + 3], wB);
          const float d0 = 1.f + __expf(-a0), d1 = 1.f + __expf(-a1);
          bad |= (i < n) & !(div_ok(a0, d0) & div_ok(a1, d1));
          const uint32_t v = pk2(div_fast(a0, d0), div_fast(a1, d1));
          y[i] = i < n ? v : 0u;
        }
        if (bad) {  // rare: the operator for every row (equal to the fast path wherever that held)
#pragma unroll
          for (int i = 0; i < kPT; i++) {
            const float y0 = conv_silu(xa[i], xa[i + 1], xa[i + 2], xa[i + 3], wA);
            const float y1 = conv_silu(xb[i], xb[i + 1], xb[i + 2], xb[i + 3], wB);
            y[i] = i < n ? pk2(y0, y1) : 0u;
          }
        }
        if (n == kPT) {  // next window = raw rows n−3 … n−1
#pragma unroll
          for (int r = 0; r < 3; r++) wa[r] = xa[kPT + r], wb[r] = xb[kPT + r];
        } else {
#pragma unroll
          for (int q = 1; q < kPT; q++)
            if (q == n) {
#pragma unroll
              for (int r = 0; r < 3; r++) wa[r] = xa[q + r], wb[r] = xb[q + r];
            }
        }
        if (pl == 2) {
          if (c >= 2) nbar_sync(kBarFree + s, 128 + 64);  // slot s: the norm of tile c−2 done
#pragma unroll
          for (int i = 0; i < kPT; i++) *reinterpret_cast<uint32_t*>(&F.vb[i][2 * m]) = y[i];
          if (m < kPT) F.beta[m] = m < n ? beta_fast(R.br[m], h) : 0.f;
        } else {
          bf16(*dst)[kKdaD] = pl == 0 ? sm.qb : sm.kb;
#pragma unroll
          for (int i = 0; i < kPT; i++) *reinterpret_cast<uint32_t*>(&dst[i][2 * m]) = y[i];
          const float s2 = ws_l2_half(y, lane);
          if (!(lane & 2)) sm.l2[pl][pw & 1][8 * (lane & 1) + ((lane >> 2) & 7)] = s2;
        }
      } else {  // gate: g2 of channels 2m, 2m+1 and their in-tile cumulative sums (rows ≥ n: g2 = 0)
        float ga[kPT], gb[kPT];
        bool bad = false;
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          const uint32_t u = i < n ? *reinterpret_cast<const uint32_t*>(&R.gr[i][2 * m]) : 0u;
          const float x0 = expA * (lo_bf(u) + dtp.x), x1 = expA * (hi_bf(u) + dtp.y);
          const float d0 = 1.f + __expf(-x0), d1 = 1.f + __expf(-x1);
          bad |= (i < n) & !(rcp_ok(d0) & rcp_ok(d1));
          const float e0 = kKdaLowerBound * rcp_fast(d0) * kLog2e, e1 = kKdaLowerBound * rcp_fast(d1) * kLog2e;
          ga[i] = i < n ? e0 : 0.f;
          gb[i] = i < n ? e1 : 0.f;
        }
        if (bad) {
#pragma unroll
          for (int i = 0; i < kPT; i++) {
            const uint32_t u = i < n ? *reinterpret_cast<const uint32_t*>(&R.gr[i][2 * m]) : 0u;
            ga[i] = i < n ? gate_g2(lo_bf(u), dtp.x, expA) : 0.f;
            gb[i] = i < n ? gate_g2(hi_bf(u), dtp.y, expA) : 0.f;
          }
        }
        float ra = 0.f, rb = 0.f;
#pragma unroll
        for (int i = 0; i < kPT; i++) {
          ra = ra + ga[i], rb = rb + gb[i];
          *reinterpret_cast<float2*>(&sm.cum[i][2 * m]) = make_float2(ra, rb);
        }
      }
      nbar_sync(kBarPrep, 256);
      // ---- P3: inputs of tile c+2 into stage s (free since P1); decayed operands (one bf16 rounding each), λ_c
      if (c + 2 < ntile) ws_issue(sm.r[s], in, h, row0, T, c + 2, p);
      cp_commit();
      if (c > 0) nbar_sync(kBarKi, 64 + 256);  // L / M_qk of tile c−1 done with k⁻
      {
        const int mp = p & 63;
        const float2 cC = *reinterpret_cast<const float2*>(&sm.cum[kPT - 1][2 * mp]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int i = (p >> 6) + 4 * k;
          const uint32_t qq = *reinterpret_cast<const uint32_t*>(&sm.qb[i][2 * mp]);
          const uint32_t kq = *reinterpret_cast<const uint32_t*>(&sm.kb[i][2 * mp]);
          const float2 cu = *reinterpret_cast<const float2*>(&sm.cum[i][2 * mp]);
          const float rqi = rsqrtf(sm.l2[0][0][i] + sm.l2[0][1][i] + kKdaL2Eps);
          const float rki = rsqrtf(sm.l2[1][0][i] + sm.l2[1][1][i] + kKdaL2Eps);
          const float qn0 = lo_bf(qq) * rqi, kn0 = lo_bf(kq) * rki, qn1 = hi_bf(qq) * rqi, kn1 = hi_bf(kq) * rki;
          const float lam0 = ex2(cu.x), lami0 = ex2(-cu.x), lamr0 = ex2(cC.x - cu.x);
          const float lam1 = ex2(cu.y), lami1 = ex2(-cu.y), lamr1 = ex2(cC.y - cu.y);
          *reinterpret_cast<uint32_t*>(&F.qt[i][2 * mp]) = pk2(qn0 * lam0 * kQScale, qn1 * lam1 * kQScale);
          *reinterpret_cast<uint32_t*>(&F.kt[i][2 * mp]) = pk2(kn0 * lam0, kn1 * lam1);
          *reinterpret_cast<uint32_t*>(&sm.ki[i][2 * mp]) = pk2(kn0 * lami0, kn1 * lami1);
          *reinterpret_cast<uint32_t*>(&F.kr[i][2 * mp]) = pk2(kn0 * lamr0, kn1 * lamr1);
        }
        if (p < 64) *reinterpret_cast<float2*>(&F.lamc[2 * mp]) = make_float2(ex2(cC.x), ex2(cC.y));
      }
      nbar_arrive(kBarReady + s, kWsThreads);
    }
    if (pl < 3) {  // conv state = raw rows T−3 … T−1
#pragma unroll
      for (int r = 0; r < 3; r++)
        *reinterpret_cast<uint32_t*>(st.conv + size_t(r) * kKdaQKV + chan(c0)) = pk2(wa[r], wb[r]);
    }
  }
}

// ---- launches ----------------------------------------------------------------------------------------------------
template <bool SPEC, bool PEND>
void launch_dec(const KdaW& w, const KdaIn& in, bf16* core, bf16* o, KdaState* const* states, KdaRec* const* recs,
                KdaRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kKdaH * kNC, B);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = sizeof(DecSmem);
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = kNC, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.numAttrs = 1;
  if (p380::on(M)) {  // programmatic dependent of the projection before it (the kernel's PDL entry is always there)
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  cfg.attrs = at;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kda_dec_kernel<SPEC, PEND>, w, in, core, o, states, seq_start, recs, pend, npend));
}

void launch_pre(const KdaW& w, const KdaIn& in, bf16* core, bf16* o, KdaState* const* states, const int* seq_start,
                int B, cudaStream_t s) {
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(kda_pre_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(PreSmem))));
    return true;
  }();
  (void)attr;
  kda_pre_kernel<<<dim3(kKdaH, B), kThreads, sizeof(PreSmem), s>>>(w, in, core, o, states, seq_start);
  CUDA_CHECK(cudaGetLastError());
}

constexpr size_t kWsSmemMax = 101376;  // GB10 opt-in shared memory per block
static_assert(sizeof(WsSmem) <= kWsSmemMax, "P660 smem");

template <int V>
void launch_ws(const KdaW& w, const KdaIn& in, bf16* core, bf16* o, KdaState* const* states, const int* seq_start,
               int B, cudaStream_t s) {
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(kda_pre_ws_kernel<V>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(WsSmem))));
    return true;
  }();
  (void)attr;
  kda_pre_ws_kernel<V><<<dim3(kKdaH, B), kWsThreads, sizeof(WsSmem), s>>>(w, in, core, o, states, seq_start);
  CUDA_CHECK(cudaGetLastError());
}

static_assert(sizeof(Ws3Smem) <= kWsSmemMax, "P662 smem");

void launch_ws3(const KdaW& w, const KdaIn& in, bf16* core, bf16* o, KdaState* const* states, const int* seq_start,
                int B, cudaStream_t s) {
  static const bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(kda_pre_ws3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(Ws3Smem))));
    return true;
  }();
  (void)attr;
  kda_pre_ws3_kernel<<<dim3(kKdaH, B), kWsThreads, sizeof(Ws3Smem), s>>>(w, in, core, o, states, seq_start);
  CUDA_CHECK(cudaGetLastError());
}

float bf16_host(const uint8_t* p) {
  uint16_t u;
  std::memcpy(&u, p, 2);
  uint32_t x = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

}  // namespace

KdaW kda_upload(const Weights& W, int layer) {
  const std::string p = "model.language_model.layers." + std::to_string(layer) + ".self_attn.";
  // this rank's part along dim 0: the table may hand the slice (d0) or the whole tensor (rep)
  auto part = [&](const std::string& n, size_t per_rank, const char* dtype) {
    if (W.info(p + n).dtype != dtype) qlog::fail("kda", "%s%s: dtype %s, want %s", p.c_str(), n.c_str(),
                                                  W.info(p + n).dtype.c_str(), dtype);
    std::vector<int64_t> sh;
    auto b = W.slice(p + n, &sh);
    const size_t es = dtype_size(dtype), e = b.size() / es;
    if (e == per_rank) return b;
    if (e == 2 * per_rank) return std::vector<uint8_t>(b.begin() + W.rank() * per_rank * es,
                                                       b.begin() + (W.rank() + 1) * per_rank * es);
    qlog::fail("kda", "%s%s: %zu elements on this rank, want %zu", p.c_str(), n.c_str(), e, per_rank);
  };
  std::vector<float> cw(size_t(kKdaQKV) * 4);
  const char* convs[3] = {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"};
  for (int f = 0; f < 3; f++) {
    const auto b = part(convs[f], size_t(kKdaP) * 4, "BF16");
    for (size_t i = 0; i < size_t(kKdaP) * 4; i++) cw[size_t(f) * kKdaP * 4 + i] = bf16_host(b.data() + 2 * i);
  }
  const auto al = part("A_log", kKdaH, "F32"), dt = part("dt_bias", kKdaP, "F32");
  const auto nw = part("o_norm.weight", kKdaD, "BF16");
  std::vector<float> ea(kKdaH);
  for (int h = 0; h < kKdaH; h++) {
    float a;
    std::memcpy(&a, al.data() + 4 * h, 4);
    ea[h] = std::exp(a);
  }
  // one block: conv_w [12288][4] f32 | dt_bias [4096] f32 | expA [32] f32 | norm_w [128] bf16
  const size_t oc = 0, od = oc + cw.size() * 4, oa = od + dt.size(), on = oa + 4 * kKdaH, tot = on + nw.size();
  uint8_t* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, tot));
  std::vector<uint8_t> hb(tot);
  std::memcpy(hb.data() + oc, cw.data(), cw.size() * 4);
  std::memcpy(hb.data() + od, dt.data(), dt.size());
  std::memcpy(hb.data() + oa, ea.data(), 4 * kKdaH);
  std::memcpy(hb.data() + on, nw.data(), nw.size());
  CUDA_CHECK(cudaMemcpy(d, hb.data(), tot, cudaMemcpyHostToDevice));
  KdaW k;
  k.conv_w = reinterpret_cast<const float*>(d + oc);
  k.dt_bias = reinterpret_cast<const float*>(d + od);
  k.expA = reinterpret_cast<const float*>(d + oa);
  k.norm_w = reinterpret_cast<const bf16*>(d + on);
  return k;
}

size_t kda_state_bytes() { return kSBytes + kConvBytes; }

KdaState kda_state_at(void* blob) {
  KdaState s;
  s.S = static_cast<float*>(blob);
  s.conv = reinterpret_cast<bf16*>(static_cast<uint8_t*>(blob) + kSBytes);
  return s;
}

void kda_copy_states(void* const* dst, const void* const* src, int n, cudaStream_t s) {
  if (n <= 0) return;
  kda_blob_kernel<<<dim3(64, n), kThreads, 0, s>>>(dst, src, kda_state_bytes() / 16);
  CUDA_CHECK(cudaGetLastError());
}

void kda_clear(void* const* blobs, int n, cudaStream_t s) {
  if (n <= 0) return;
  kda_blob_kernel<<<dim3(64, n), kThreads, 0, s>>>(blobs, nullptr, kda_state_bytes() / 16);
  CUDA_CHECK(cudaGetLastError());
}

size_t kda_rec_bytes() { return size_t(kKdaRecRows) * kKdaRecRowBytes; }

KdaRec kda_rec_at(void* base) {  // row 0's eg | dl | k | x; every offset a multiple of 16 B
  KdaRec r;
  r.eg = static_cast<float*>(base);
  r.dl = r.eg + kKdaP;
  r.k = r.dl + kKdaP;
  r.x = reinterpret_cast<bf16*>(r.k + kKdaP);
  return r;
}

void kda_forward(KdaKind kind, const KdaW& w, const KdaIn& in, bf16* core, KdaState* const* states,
                 const int* seq_start, int B, int M, cudaStream_t s, bf16* o_tap) {
  if (B <= 0 || M <= 0) return;
  if (kind == KdaKind::dec)
    launch_dec<false, false>(w, in, core, o_tap, states, nullptr, nullptr, nullptr, seq_start, B, M, s);
  else if (!patch::on(patch::kda_pf_ws)) launch_pre(w, in, core, o_tap, states, seq_start, B, s);
  else if (patch::on(patch::kda_pf_ws3)) launch_ws3(w, in, core, o_tap, states, seq_start, B, s);    // P662
  else if (patch::on(patch::kda_pf_ws2)) launch_ws<2>(w, in, core, o_tap, states, seq_start, B, s);  // P661
  else launch_ws<1>(w, in, core, o_tap, states, seq_start, B, s);                                    // P660
}

void kda_verify(const KdaW& w, const KdaIn& in, bf16* core, KdaState* const* states, KdaRec* const* recs,
                KdaRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s) {
  if (B <= 0 || M <= 0) return;
  if (M > B * kKdaRecRows) qlog::fail("kda", "kda_verify: %d rows > %d sequences × %d", M, B, kKdaRecRows);
  launch_dec<true, true>(w, in, core, nullptr, states, recs, pend, npend, seq_start, B, M, s);
}

void kda_commit(KdaState* const* states, KdaRec* const* recs, const int* n, int L, int B, cudaStream_t s) {
  if (L <= 0 || B <= 0) return;
  kda_commit_kernel<<<dim3(kKdaH * (kKdaD / kCmRows), L * B), kThreads, 0, s>>>(states, recs, n, B);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace glm53f
