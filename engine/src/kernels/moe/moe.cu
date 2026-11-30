// moe.cu — GLM-5.3-Flash routed MoE (contract and math: moe.h). Skeleton × format policy: the regime kernels below
// (persistent decode/mid launch, prefill tiles, routing, combine) see the weights only through fmt_nvfp4.cuh
// (super-chunk loads, dq_pair, global-scale lift); a new expert format = a new policy + its bit test.
//
// kDec (M ≤ 128): k_dec, one persistent launch of resident warps on one integer queue —
//   router items   (tile of 16 experts, K part of 128, row group of 32): bf16 router fragments × x rows (mma, fp32),
//                  fp32 partials; the last part of a (tile, row group) adds the 32 partials in part order → logits.
//                  Tile 0's items also write x in B-fragment order (xf) for the gate/up items.
//   tail items     (4 rows): sigmoid / bias / top-8 / renormalise ×2.5 (vLLM topk_sigmoid), expert row masks; the last
//                  tail item builds the plan in one warp (experts by id, rows ascending, row groups of 16, row slots →
//                  pair) and releases plan_ready.
//   gate/up items  (row group G, pair i): T0 = gate rows 16i…, T1 = up rows 16i… over K 4096 (32 super-chunks, two in
//                  flight), h = SwiGLU of the pair in registers → hf (B-fragment order); counts gdone[G].
//   down items     (row group G, pair j): weights of the first two super-chunks requested, then wait gdone[G] = 64;
//                  y = bf16(acc · gs_d) → y; per (row, 32-column block) ticket: the 8th slot's item sums the row's
//                  8 slots in slot order (+ shared) → out.
//   Items wait only on earlier items (queue order) and every warp is resident — no deadlock; no CTA barrier inside the
//   loop. The last warp out resets every counter (graph replays need no memset). PDL: router weights before
//   griddepcontrol.wait, launch_dependents at entry.
// kPrefill: k_pf_router → k_pf_topk → k_pf_scan → k_pf_place → k_pf_gemm<up> → k_pf_gemm<down + combine>, in passes of
//   ≤ max_pf_rows rows. Tiles of 256 weight rows (8 pairs) × 64 rows of one expert, 8 warps (2 pairs × 32 rows each),
//   4-stage cp.async ring of 2 k-steps (weights 4 KB + scales 512 B + rows 5 KB), 2 CTAs an SM; an expert's tiles are
//   neighbours in launch order (weights shared through L2).
// Both paths compute every element with the same MMA chain over K in k order (and the router's 8-part fold), so their
// bits agree row by row (moe.h).
#include <algorithm>
#include <cstring>

#include "kernels/moe/moe.h"
#include "kernels/moe/fmt_nvfp4.cuh"
#include "core/log.h"

namespace glm53f::moe {

namespace {
namespace F = nvfp4;

constexpr int kRT = kE / 16;          // 18 router tiles of 16 experts
constexpr int kRP = 32;               // router K parts (one 4-KB A load a warp item)
constexpr int kRKS = kH / 16 / kRP;   // 32 k-steps a part
constexpr int kRG = 32;               // router row group (4 n8)
constexpr int kNRG = kDecMax / kRG;   // 4
constexpr int kGR = 16;               // expert row group (2 n8)
constexpr int kMaxPairsD = kDecMax * kTopK;      // 1024
constexpr int kMaxGrpD = kE + kMaxPairsD / kGR;  // 352
constexpr int kCB = kH / 32;          // dec combine blocks (32 columns)
constexpr int kPfCB = kH / 256;       // prefill combine blocks (256 columns)
constexpr int kTileP = 64;            // prefill rows (pairs) a tile
constexpr int kThreads = 256;

struct DecPlan {
  int ngrp, npair, ndist, pad;
  int4 grp[kMaxGrpD];      // (expert, first pair, rows, -)
  int prow[kMaxPairsD];    // row of a pair (pairs by expert id, rows ascending)
  int rpair[kMaxPairsD];   // [row][slot] → pair
  int ids[kMaxPairsD];     // [row][slot] expert
  float wts[kMaxPairsD];   // [row][slot] weight
  int eoff[kE];            // first pair of an expert (plan scratch)
};
struct DecSync {           // all zero between calls
  unsigned queue, exits, taildone, plan_ready;
  unsigned rtile[kRT * kNRG];
  unsigned rgdone[kNRG];
  unsigned gdone[kMaxGrpD];
  unsigned msk[kE][kDecMax / 32];
  unsigned ccnt[kDecMax * kCB];
  unsigned updone;             // gate/up items done (phase stamp)
  unsigned long long ts[6];    // %globaltimer: start, plan ready, last gate/up item, last warp out, logits, tail (tests)
};

struct DecArgs {
  const uint8_t* ex;
  const float* gs;
  const uint4* rt;
  const float* bias;
  const bf16* x;
  int ldx, M, ldo;
  bf16* out;
  const bf16* shared;
  int* ids_out;
  float* w_out;
  float *rpart, *logits;
  bf16 *xf, *hf, *y;
  DecPlan* P;
  DecSync* S;
};
}  // namespace

struct MoeW {
  uint8_t* ex = nullptr;   // [288][kExpertBytes]
  float* gs = nullptr;     // [288][3] global scales × 128: gate, up, down
  uint4* rt = nullptr;     // router A fragments [18 tiles][256 k-steps][32 lanes]
  float* bias = nullptr;   // [288]
};

struct MoeScratch {
  int max_pf = 0, nblk_dec = 0, last_kind = 0, last_M = 0;
  // kDec
  DecPlan* P = nullptr;
  DecSync* S = nullptr;
  float *rpart = nullptr, *dlogits = nullptr;
  bf16 *xf = nullptr, *hf = nullptr, *dy = nullptr;
  // kPrefill (rows ≤ max_pf a pass)
  float *plogits = nullptr, *pw = nullptr;
  int* pids = nullptr;
  unsigned long long* bmsk = nullptr;  // [blk][288]
  int* bbase = nullptr;                // [blk][288]
  int* eoff = nullptr;                 // [288]
  int4* tiles = nullptr;               // (expert, first pair, rows, -)
  int* meta = nullptr;                 // [0] tiles, [1] distinct experts
  int *prow = nullptr, *rpair = nullptr;
  bf16 *ph = nullptr, *py = nullptr;
  unsigned* pcnt = nullptr;            // [rows][16] combine tickets (zero between calls)
};

namespace {
// ---- device helpers ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint4 ld_stream(const void* p) {  // weights: read once, not kept in L1
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_ge(const unsigned* p, unsigned v, int lane) {
  if (lane == 0)
    while (ld_acquire(p) < v) __nanosleep(64);
  __syncwarp();
}
__device__ __forceinline__ void mma(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  mma(c, a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
// element offset of k inside a row in B-fragment order (32-k blocks; lane q's 16 B = k 2q,2q+1 | +8 | +16 | +24)
__host__ __device__ __forceinline__ int frag_off(int k) {
  return (k & ~31) + ((k & 7) >> 1) * 8 + ((k >> 4) & 1) * 4 + ((k >> 3) & 1) * 2 + (k & 1);
}
// clamped SwiGLU (zai upstream: gate = min(gate, limit), up = clamp(up, ±limit)); g, u already bf16 values:
// h = bf16(silu(g') · u') with silu in fp32 = g' / (1 + exp(−g')) (IEEE divide, accurate exp), one rounding
__device__ __forceinline__ bf16 swiglu(float g, float u) {
  if (g > kSwigluLimit) g = kSwigluLimit;
  if (u > kSwigluLimit) u = kSwigluLimit;
  if (u < -kSwigluLimit) u = -kSwigluLimit;
  return __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u));
}
// order-preserving uint key of a float (larger float → larger key)
__device__ __forceinline__ unsigned fkey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---- routing of one row (one warp): sigmoid, noaux_tc top-8, renormalise, ×2.5 (upstream grouped_topk semantics) ---
// lane holds experts 32i + lane, i < 9. Slot k = k-th argmax round of s + bias (ties → lower id); w = s · (2.5 / Σ s),
// Σ in slot order. Lane k < 8 returns (id, w) of slot k.
__device__ __forceinline__ void route_row(const float* lrow, const float* bias, int lane, int& id_out, float& w_out) {
  float s[9], c[9];
#pragma unroll
  for (int i = 0; i < 9; i++) {
    const int e = 32 * i + lane;
    float v = 1.0f / (1.0f + __expf(-__ldcg(lrow + e)));
    if (isnan(v) || isinf(v)) v = 0.f;
    s[i] = v;
    c[i] = __fadd_rn(v, __ldg(bias + e));
  }
  unsigned taken = 0;
  float sum = 0.f;
  int myid = 0;
  float mys = 0.f;
#pragma unroll
  for (int k = 0; k < kTopK; k++) {
    unsigned best = 0;
    int bi = 9;
#pragma unroll
    for (int i = 0; i < 9; i++) {
      const unsigned key = fkey(c[i]);
      if (!((taken >> i) & 1) && (bi == 9 || key > best)) { best = key; bi = i; }
    }
    const unsigned gbest = __reduce_max_sync(~0u, bi < 9 ? best : 0u);
    const unsigned id = __reduce_min_sync(~0u, (bi < 9 && best == gbest) ? unsigned(32 * bi + lane) : 0xffffffffu);
    float sv = 0.f;
#pragma unroll
    for (int i = 0; i < 9; i++)
      if (unsigned(32 * i + lane) == id) { taken |= 1u << i; sv = s[i]; }
    sv = __shfl_sync(~0u, sv, int(id & 31));
    sum = __fadd_rn(sum, sv);
    if (lane == k) { myid = int(id); mys = sv; }
  }
  const float scale = kRouteScale / (sum > 0.f ? sum : 1.f);
  id_out = myid;
  w_out = __fmul_rn(mys, scale);
}

// ---- kDec: router item ----------------------------------------------------------------------------------------------
template <int NB>
__device__ void dec_router(const DecArgs& a, int t, int p, int rg, int lane, bool first) {
  const int r = lane >> 2, q = lane & 3, M = a.M, r0 = kRG * rg;
  const uint4* A = a.rt + (size_t(t) * (kH / 16) + p * kRKS) * 32 + lane;
  uint4 w[kRKS];
#pragma unroll
  for (int j = 0; j < kRKS; j++) w[j] = ld_stream(A + j * 32);  // before the wait (weights)
  if (first) pdl_wait();
  uint32_t bw[NB][kRKS][2];
#pragma unroll
  for (int n = 0; n < NB; n++) {
    const int row = r0 + 8 * n + r;
    const bf16* xr = a.x + size_t(row < M ? row : 0) * a.ldx + 16 * p * kRKS + 2 * q;
#pragma unroll
    for (int j = 0; j < kRKS; j++) {
      bw[n][j][0] = row < M ? __ldg(reinterpret_cast<const uint32_t*>(xr + 16 * j)) : 0u;
      bw[n][j][1] = row < M ? __ldg(reinterpret_cast<const uint32_t*>(xr + 16 * j + 8)) : 0u;
    }
  }
  float acc[NB][4];
#pragma unroll
  for (int n = 0; n < NB; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int j = 0; j < kRKS; j++)
#pragma unroll
    for (int n = 0; n < NB; n++) mma(acc[n], w[j].x, w[j].y, w[j].z, w[j].w, bw[n][j][0], bw[n][j][1]);
  if (t == 0)  // x → B-fragment order for the gate/up items
#pragma unroll
    for (int n = 0; n < NB; n++) {
      const int row = r0 + 8 * n + r;
      if (row < M)
#pragma unroll
        for (int j = 0; j < kRKS; j++) {
          const int ks = p * kRKS + j;
          *reinterpret_cast<uint2*>(a.xf + size_t(row) * kH + 32 * (ks >> 1) + 8 * q + 4 * (ks & 1)) =
              make_uint2(bw[n][j][0], bw[n][j][1]);
        }
    }
#pragma unroll
  for (int n = 0; n < NB; n++)
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int row = r0 + 8 * n + 2 * q + (c & 1), e = 16 * t + r + 8 * (c >> 1);
      if (row < M) a.rpart[(size_t(p) * kDecMax + row) * kE + e] = acc[n][c];
    }
  __threadfence();
  __syncwarp();
  unsigned old = 0;
  if (lane == 0) old = atomicAdd(&a.S->rtile[t * kNRG + rg], 1u);
  old = __shfl_sync(~0u, old, 0);
  if (old != kRP - 1) return;
  __threadfence();
  const int nrow = min(kRG, M - r0);
  for (int i = lane; i < 16 * nrow; i += 32) {  // logits = ((p0 + p1) + …) + p31
    const int row = r0 + (i >> 4), e = 16 * t + (i & 15);
    float s = 0.f;
#pragma unroll
    for (int pp = 0; pp < kRP; pp++) s = __fadd_rn(s, __ldcg(a.rpart + (size_t(pp) * kDecMax + row) * kE + e));
    a.logits[size_t(row) * kE + e] = s;
  }
  __threadfence();
  __syncwarp();
  if (lane == 0) {
    a.S->rtile[t * kNRG + rg] = 0;
    if (atomicAdd(&a.S->rgdone[rg], 1u) == kRT - 1 && rg == 0) a.S->ts[4] = gtime();
  }
}

// ---- kDec: plan (one warp, after every tail item) -------------------------------------------------------------------
__device__ void dec_plan(const DecArgs& a, int lane) {
  __threadfence();
  const int M = a.M, NW = (M + 31) >> 5;
  DecPlan* P = a.P;
  unsigned m[9][kDecMax / 32];
  int cnt[9], sd = 0, sc = 0, sg = 0;
#pragma unroll
  for (int i = 0; i < 9; i++) {  // lane owns experts 9·lane … 9·lane + 8 (id order across lanes)
    const int e = 9 * lane + i;
    cnt[i] = 0;
#pragma unroll
    for (int w = 0; w < kDecMax / 32; w++) {
      m[i][w] = w < NW ? __ldcg(&a.S->msk[e][w]) : 0u;
      cnt[i] += __popc(m[i][w]);
    }
    sd += cnt[i] > 0;
    sc += cnt[i];
    sg += (cnt[i] + kGR - 1) / kGR;
  }
  int id = sd, ic = sc, ig = sg;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int xd = __shfl_up_sync(~0u, id, o), xc = __shfl_up_sync(~0u, ic, o), xg = __shfl_up_sync(~0u, ig, o);
    if (lane >= o) { id += xd; ic += xc; ig += xg; }
  }
  int pb = ic - sc, gb = ig - sg;
#pragma unroll
  for (int i = 0; i < 9; i++) {
    const int e = 9 * lane + i;
    P->eoff[e] = pb;
    if (cnt[i]) {
      for (int g = 0; g * kGR < cnt[i]; g++) P->grp[gb + g] = make_int4(e, pb + kGR * g, min(kGR, cnt[i] - kGR * g), 0);
      int k = pb;
#pragma unroll
      for (int w = 0; w < kDecMax / 32; w++)
        for (unsigned b = m[i][w]; b; b &= b - 1) P->prow[k++] = 32 * w + __ffs(b) - 1;
    }
    pb += cnt[i];
    gb += (cnt[i] + kGR - 1) / kGR;
  }
  __syncwarp();
  for (int idx = lane; idx < M * kTopK; idx += 32) {  // row slots → pair (rows ascending inside an expert)
    const int row = idx / kTopK, e = __ldcg(&P->ids[idx]);
    int rank = 0;
#pragma unroll
    for (int w = 0; w < kDecMax / 32; w++)
      if (w < (row >> 5)) rank += __popc(__ldcg(&a.S->msk[e][w]));
    rank += __popc(__ldcg(&a.S->msk[e][row >> 5]) & ((1u << (row & 31)) - 1u));
    P->rpair[idx] = __ldcg(&P->eoff[e]) + rank;
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 9; i++)
#pragma unroll
    for (int w = 0; w < kDecMax / 32; w++)
      if (w < NW) a.S->msk[9 * lane + i][w] = 0u;
  if (lane == 31) {
    P->ngrp = ig;
    P->npair = ic;
    P->ndist = id;
  }
  __threadfence();
  __syncwarp();
  if (lane == 0) {
    a.S->ts[1] = gtime();
    atomicExch(&a.S->plan_ready, 1u);
  }
}

// tail item: rows 4·ti … 4·ti + 3
__device__ void dec_tail(const DecArgs& a, int ti, int lane, int ntail) {
  const int M = a.M, r0 = 4 * ti;
  wait_ge(&a.S->rgdone[r0 / kRG], kRT, lane);
  __threadfence();
  for (int row = r0; row < min(r0 + 4, M); row++) {
    int id;
    float w;
    route_row(a.logits + size_t(row) * kE, a.bias, lane, id, w);
    if (lane < kTopK) {
      a.P->ids[row * kTopK + lane] = id;
      a.P->wts[row * kTopK + lane] = w;
      if (a.ids_out) a.ids_out[row * kTopK + lane] = id;
      if (a.w_out) a.w_out[row * kTopK + lane] = w;
      atomicOr(&a.S->msk[id][row >> 5], 1u << (row & 31));
    }
  }
  __threadfence();
  __syncwarp();
  unsigned old = 0;
  if (lane == 0) old = atomicAdd(&a.S->taildone, 1u);
  old = __shfl_sync(~0u, old, 0);
  if (old == unsigned(ntail - 1)) {
    if (lane == 0) a.S->ts[5] = gtime();
    dec_plan(a, lane);
  }
}

// ---- kDec: gate/up item (row group G, pair i) ----------------------------------------------------------------------
struct Super {
  uint4 w[4];
  uint2 s;  // scale words (h = 0, 1) of row r = lane / 4 at chunk g = lane % 4 (the block is in lane order)
};
__device__ __forceinline__ uint2 ld_stream8(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
// a super-chunk: four 512-B weight requests and one 256-B scale request (every lane a distinct 8 B)
__device__ __forceinline__ void super_load(Super& d, const uint8_t* p, int lane) {
#pragma unroll
  for (int g = 0; g < 4; g++) d.w[g] = ld_stream(p + g * 512 + lane * 16);
  d.s = ld_stream8(p + 2048 + 8 * lane);
}
// one super-chunk of a pair × NB n8 row tiles; b[n][g] = the rows' B words of chunk g (uint4: k-steps 2g, 2g+1)
template <int NB>
__device__ __forceinline__ void super_mma(const Super& c, const uint4 (&b)[NB][4], float (&acc)[2][NB][4]) {
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int src = (threadIdx.x & 28) | g;  // lane (r, g) holds row r's words of chunk g
    const uint32_t sw[2] = {__shfl_sync(~0u, c.s.x, src), __shfl_sync(~0u, c.s.y, src)};
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t a0[4], a1[4];
      F::dq_pair(c.w[g], sw[h], h, a0, a1);
#pragma unroll
      for (int n = 0; n < NB; n++) {
        const uint32_t b0 = h ? b[n][g].z : b[n][g].x, b1 = h ? b[n][g].w : b[n][g].y;
        mma4(acc[0][n], a0, b0, b1);
        mma4(acc[1][n], a1, b0, b1);
      }
    }
  }
}
// stream NSC super-chunks of a pair (two in flight) against NB n8 rows of B rows src[n] (frag order, K = 128·NSC)
template <int NB, int NSC>
__device__ __forceinline__ void pair_chain(const uint8_t* W, Super& c0, Super& c1, const bf16* const (&src)[NB],
                                           int lane, float (&acc)[2][NB][4]) {
  const int q = lane & 3;
  if constexpr (NB == 1) {  // B words of a super-chunk requested with its weights (two in flight)
    auto ldb = [&](uint4 (&b)[1][4], int sc) {
#pragma unroll
      for (int g = 0; g < 4; g++)
        b[0][g] = src[0] ? __ldcg(reinterpret_cast<const uint4*>(src[0] + 32 * (4 * sc + g) + 8 * q))
                         : make_uint4(0, 0, 0, 0);
    };
    uint4 b0[1][4], b1[1][4];
    ldb(b0, 0);
    ldb(b1, 1);
#pragma unroll 1
    for (int sc = 0; sc < NSC; sc += 2) {
      super_mma<1>(c0, b0, acc);
      if (sc + 2 < NSC) {
        super_load(c0, W + size_t(sc + 2) * F::kSuperB, lane);
        ldb(b0, sc + 2);
      }
      super_mma<1>(c1, b1, acc);
      if (sc + 3 < NSC) {
        super_load(c1, W + size_t(sc + 3) * F::kSuperB, lane);
        ldb(b1, sc + 3);
      }
    }
  } else {  // NB = 2: B words loaded per super-chunk (registers)
#pragma unroll 1
  for (int sc = 0; sc < NSC; sc += 2) {
    uint4 b[NB][4];
#pragma unroll
    for (int n = 0; n < NB; n++)
#pragma unroll
      for (int g = 0; g < 4; g++)
        b[n][g] = src[n] ? __ldcg(reinterpret_cast<const uint4*>(src[n] + 32 * (4 * sc + g) + 8 * q))
                         : make_uint4(0, 0, 0, 0);
    super_mma<NB>(c0, b, acc);
    if (sc + 2 < NSC) super_load(c0, W + size_t(sc + 2) * F::kSuperB, lane);
#pragma unroll
    for (int n = 0; n < NB; n++)
#pragma unroll
      for (int g = 0; g < 4; g++)
        b[n][g] = src[n] ? __ldcg(reinterpret_cast<const uint4*>(src[n] + 32 * (4 * sc + 4 + g) + 8 * q))
                         : make_uint4(0, 0, 0, 0);
    super_mma<NB>(c1, b, acc);
    if (sc + 3 < NSC) super_load(c1, W + size_t(sc + 3) * F::kSuperB, lane);
  }
  }
}

template <int NB>
__device__ void dec_up(const DecArgs& a, int G, int i, int lane) {
  const int r = lane >> 2, q = lane & 3;
  const int4 gr = __ldcg(&a.P->grp[G]);
  const int e = gr.x, p0 = gr.y, n = gr.z;
  const uint8_t* W = a.ex + size_t(e) * kExpertBytes + size_t(i) * F::kUpPairB;
  Super c0, c1;
  super_load(c0, W, lane);
  super_load(c1, W + F::kSuperB, lane);
  const bf16* src[NB];
#pragma unroll
  for (int nn = 0; nn < NB; nn++) {
    const int tg = 8 * nn + r;
    src[nn] = tg < n ? a.xf + size_t(__ldcg(&a.P->prow[p0 + tg])) * kH : nullptr;
  }
  float acc[2][NB][4];
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int nn = 0; nn < NB; nn++) acc[t][nn][0] = acc[t][nn][1] = acc[t][nn][2] = acc[t][nn][3] = 0.f;
  pair_chain<NB, F::kUpSC>(W, c0, c1, src, lane, acc);
  const float gg = __ldg(a.gs + 3 * e), gu = __ldg(a.gs + 3 * e + 1);
#pragma unroll
  for (int nn = 0; nn < NB; nn++)
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int tg = 8 * nn + 2 * q + (c & 1);
      if (tg < n) {
        const int inter = 16 * i + r + 8 * (c >> 1);
        a.hf[size_t(p0 + tg) * kI + frag_off(inter)] = swiglu(bf16r(__fmul_rn(acc[0][nn][c], gg)), bf16r(__fmul_rn(acc[1][nn][c], gu)));
      }
    }
  __threadfence();
  __syncwarp();
  if (lane == 0) {
    atomicAdd(&a.S->gdone[G], 1u);
    if (atomicAdd(&a.S->updone, 1u) == unsigned(__ldcg(&a.P->ngrp) * F::kUpPairs - 1)) a.S->ts[2] = gtime();
  }
}

// ---- kDec: down item (row group G, pair j) + combine ---------------------------------------------------------------
template <int NB>
__device__ void dec_down(const DecArgs& a, int G, int j, int lane) {
  const int r = lane >> 2, q = lane & 3;
  const int4 gr = __ldcg(&a.P->grp[G]);
  const int e = gr.x, p0 = gr.y, n = gr.z;
  const uint8_t* W = a.ex + size_t(e) * kExpertBytes + kUpBytes + size_t(j) * F::kDnPairB;
  Super c0, c1;
  super_load(c0, W, lane);  // before the wait
  super_load(c1, W + F::kSuperB, lane);
  wait_ge(&a.S->gdone[G], F::kUpPairs, lane);
  __threadfence();
  const bf16* src[NB];
#pragma unroll
  for (int nn = 0; nn < NB; nn++) {
    const int tg = 8 * nn + r;
    src[nn] = tg < n ? a.hf + size_t(p0 + tg) * kI : nullptr;
  }
  float acc[2][NB][4];
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int nn = 0; nn < NB; nn++) acc[t][nn][0] = acc[t][nn][1] = acc[t][nn][2] = acc[t][nn][3] = 0.f;
  pair_chain<NB, F::kDnSC>(W, c0, c1, src, lane, acc);
  const float gd = __ldg(a.gs + 3 * e + 2);
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int nn = 0; nn < NB; nn++)
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const int tg = 8 * nn + 2 * q + (c & 1);
        if (tg < n) a.y[size_t(p0 + tg) * kH + 32 * j + 16 * t + r + 8 * (c >> 1)] = __float2bfloat16_rn(__fmul_rn(acc[t][nn][c], gd));
      }
  __threadfence();
  __syncwarp();
  int row = -1;
  bool done = false;
  if (lane < n) {
    row = __ldcg(&a.P->prow[p0 + lane]);
    done = atomicAdd(&a.S->ccnt[row * kCB + j], 1u) == kTopK - 1;
  }
  unsigned bal = __ballot_sync(~0u, done);
  if (!bal) return;
  __threadfence();
  while (bal) {
    const int l = __ffs(bal) - 1;
    bal &= bal - 1;
    const int rw = __shfl_sync(~0u, row, l), col = 32 * j + lane;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; k++) {
      const int pr = __ldcg(&a.P->rpair[rw * kTopK + k]);
      const float wk = __ldcg(&a.P->wts[rw * kTopK + k]);
      s = __fadd_rn(s, __fmul_rn(wk, bf(__ldcg(a.y + size_t(pr) * kH + col))));
    }
    bf16 o = __float2bfloat16_rn(s);
    if (a.shared) o = __float2bfloat16_rn(bf(o) + bf(a.shared[size_t(rw) * a.ldo + col]));
    a.out[size_t(rw) * a.ldo + col] = o;
    if (lane == 0) a.S->ccnt[rw * kCB + j] = 0;
  }
}

// ---- kDec: the persistent launch -------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 2) k_dec(DecArgs a) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, nw = gridDim.x * (kThreads / 32);
  const int M = a.M, NRG = (M + kRG - 1) / kRG, NR = kRT * kRP * NRG, NT = (M + 3) / 4, B2 = NR + NT;
  // first items spread over the CTAs (SMs): warp w of CTA b takes item w · grid + b; then the queue
  int item = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, ngrp = -1, total = 0x7fffffff;
  bool first = true;
  if (item == 0 && lane == 0) a.S->ts[0] = gtime();
  for (;;) {
    if (item < NR) {
      const int tp = item / NRG, rg = item % NRG, t = tp / kRP, p = tp % kRP;
      const int nb = (min(kRG, M - kRG * rg) + 7) >> 3;
      switch (nb) {
        case 1: dec_router<1>(a, t, p, rg, lane, first); break;
        case 2: dec_router<2>(a, t, p, rg, lane, first); break;
        case 3: dec_router<3>(a, t, p, rg, lane, first); break;
        default: dec_router<4>(a, t, p, rg, lane, first); break;
      }
    } else {
      if (first) pdl_wait();
      if (item < B2) {
        dec_tail(a, item - NR, lane, NT);
      } else {
        if (ngrp < 0) {
          wait_ge(&a.S->plan_ready, 1u, lane);
          __threadfence();
          ngrp = __ldcg(&a.P->ngrp);
          total = B2 + ngrp * (F::kUpPairs + F::kDnPairs);
        }
        if (item >= total) break;
        const int x = item - B2;
        if (x < ngrp * F::kUpPairs) {
          const int G = x / F::kUpPairs, n = __ldcg(&a.P->grp[G].z);
          if (n > 8) dec_up<2>(a, G, x % F::kUpPairs, lane);
          else dec_up<1>(a, G, x % F::kUpPairs, lane);
        } else {
          const int y = x - ngrp * F::kUpPairs, G = y / F::kDnPairs, n = __ldcg(&a.P->grp[G].z);
          if (n > 8) dec_down<2>(a, G, y % F::kDnPairs, lane);
          else dec_down<1>(a, G, y % F::kDnPairs, lane);
        }
      }
    }
    first = false;
    unsigned nx = 0;
    if (lane == 0) nx = atomicAdd(&a.S->queue, 1u);
    item = int(__shfl_sync(~0u, nx, 0)) + nw;
  }
  unsigned old = 0;
  if (lane == 0) old = atomicAdd(&a.S->exits, 1u);
  old = __shfl_sync(~0u, old, 0);
  if (old != unsigned(nw - 1)) return;
  __threadfence();
  for (int g = lane; g < ngrp; g += 32) a.S->gdone[g] = 0;
  for (int i = lane; i < kNRG; i += 32) a.S->rgdone[i] = 0;
  if (lane == 0) {
    a.S->queue = 0;
    a.S->exits = 0;
    a.S->taildone = 0;
    a.S->plan_ready = 0;
    a.S->updone = 0;
    a.S->ts[3] = gtime();
  }
}

// ---- kPrefill ---------------------------------------------------------------------------------------------------------
// top-8 per row (warp per row, route_row), per 64-row block expert row masks
__global__ void __launch_bounds__(256) k_pf_topk(const float* __restrict__ logits, const float* __restrict__ bias, int M,
                                                 int* ids, float* wts, unsigned long long* bmsk, int* ids_out,
                                                 float* w_out) {
  const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= M) return;
  int id;
  float w;
  route_row(logits + size_t(row) * kE, bias, lane, id, w);
  if (lane < kTopK) {
    ids[row * kTopK + lane] = id;
    wts[row * kTopK + lane] = w;
    if (ids_out) ids_out[row * kTopK + lane] = id;
    if (w_out) w_out[row * kTopK + lane] = w;
    atomicOr(&bmsk[size_t(row >> 6) * kE + id], 1ull << (row & 63));
  }
}

// one CTA, thread e = expert e: rows of e in earlier blocks, pairs of e, first pair; tiles of 64 pairs (expert order)
__global__ void __launch_bounds__(320) k_pf_scan(const unsigned long long* __restrict__ bmsk, int nblk, int* bbase,
                                                 int* eoff, int4* tiles, int* meta) {
  __shared__ int ws[10][3];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  int cnt = 0;
  if (e < kE)
    for (int b0 = 0; b0 < nblk; b0 += 16) {
      int c[16];
#pragma unroll
      for (int j = 0; j < 16; j++) c[j] = b0 + j < nblk ? __popcll(__ldg(bmsk + size_t(b0 + j) * kE + e)) : 0;
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (b0 + j < nblk) {
          bbase[(b0 + j) * kE + e] = cnt;
          cnt += c[j];
        }
    }
  const int nt = (cnt + kTileP - 1) / kTileP, used = cnt > 0;
  int ic = cnt, it = nt, iu = used;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int xc = __shfl_up_sync(~0u, ic, o), xt = __shfl_up_sync(~0u, it, o), xu = __shfl_up_sync(~0u, iu, o);
    if (lane >= o) { ic += xc; it += xt; iu += xu; }
  }
  if (lane == 31) { ws[w][0] = ic; ws[w][1] = it; ws[w][2] = iu; }
  __syncthreads();
  int pc = ic - cnt, pt = it - nt;
  for (int i = 0; i < w; i++) { pc += ws[i][0]; pt += ws[i][1]; }
  if (e < kE) {
    eoff[e] = pc;
    for (int j = 0; j < nt; j++) tiles[pt + j] = make_int4(e, pc + kTileP * j, min(kTileP, cnt - kTileP * j), 0);
  }
  if (e == 319) {
    int tt = 0, uu = 0;
    for (int i = 0; i < 10; i++) { tt += ws[i][1]; uu += ws[i][2]; }
    meta[0] = tt;
    meta[1] = uu;
  }
}

__global__ void k_pf_place(const int* __restrict__ ids, const unsigned long long* __restrict__ bmsk,
                           const int* __restrict__ bbase, const int* __restrict__ eoff, int M, int* prow, int* rpair) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * kTopK) return;
  const int row = i / kTopK, e = ids[i], b = row >> 6;
  const int pair = eoff[e] + bbase[b * kE + e] + __popcll(bmsk[size_t(b) * kE + e] & ((1ull << (row & 63)) - 1ull));
  prow[pair] = row;
  rpair[i] = pair;
}

// tiles: CTA (row block bx, tile by) = 8 pairs (256 weight rows) × the tile's ≤ 64 pairs of one expert.
constexpr int kPfST = 4;                       // stages
constexpr int kPfXS = 80;                      // B row stride (64 B + 16, ldmatrix conflict-free)
constexpr int kPfStage = 8 * 512 + 8 * 64 + kTileP * kPfXS;  // 9,728
constexpr int kPfSmem = kPfST * kPfStage;     // 38,912
static_assert(kTileP * 128 * 2 <= kPfSmem && kTileP * 256 * 2 <= kPfSmem, "epilogue staging fits the ring");

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* s, const void* g, bool pred = true) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(s)), "l"(g), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp8(void* s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_u32(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&d)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

// router: CTA = 32 rows × all 288 experts, 9 warps × 2 expert tiles × 4 n8; the rows through a 2-stage cp.async ring
// of 128 k (one part a stage); per part one chain of 8 k-steps from zero, added in part order — the kDec fold.
constexpr int kPrRows = 32, kPrXS = 272;  // rows a CTA, row stride in a stage (256 B + 16: ldmatrix conflict-free)
__global__ void __launch_bounds__(288) k_pf_router(const uint4* __restrict__ rt, const bf16* __restrict__ x, int ldx,
                                                   int M, float* logits) {
  __shared__ __align__(128) uint8_t sx[2][kPrRows * kPrXS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  const int r0 = kPrRows * blockIdx.x, nrow = min(kPrRows, M - r0);
  auto load = [&](int c) {  // rows × 128 k of part c: 32 × 16 pieces of 16 B
    for (int i = tid; i < kPrRows * 16; i += 288) {
      const int rr = i >> 4, pc = i & 15;
      const bool ok = rr < nrow;
      cp16(&sx[c & 1][rr * kPrXS + pc * 16], x + size_t(r0 + (ok ? rr : 0)) * ldx + 128 * c + 8 * pc, ok);
    }
  };
  const uint4* A0 = rt + size_t(2 * warp) * (kH / 16) * 32 + lane;
  const uint4* A1 = A0 + size_t(kH / 16) * 32;
  float tot[2][4][4] = {};
  load(0);
  cp_commit();
  // lane's ldmatrix row: n8 pair (n8 2np + (lane >> 4)), row lane & 7, k half (lane >> 3) & 1
  const int lr = 8 * (lane >> 4) + (lane & 7), lk = 8 * ((lane >> 3) & 1);
#pragma unroll 1
  for (int c = 0; c < kRP; c++) {
    if (c + 1 < kRP) load(c + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    float acc[2][4][4] = {};
    const uint32_t sb = smem_u32(&sx[c & 1][0]);
#pragma unroll
    for (int j = 0; j < kRKS; j++) {
      const int ks = c * kRKS + j;
      const uint4 a0 = __ldg(A0 + ks * 32), a1 = __ldg(A1 + ks * 32);
#pragma unroll
      for (int np = 0; np < 2; np++) {
        uint32_t b[4];  // n8 2np: (k lo, k hi), n8 2np+1: (k lo, k hi)
        ldsm4(b, sb + uint32_t((16 * np + lr) * kPrXS + (16 * j + lk) * 2));
#pragma unroll
        for (int h = 0; h < 2; h++) {
          mma(acc[0][2 * np + h], a0.x, a0.y, a0.z, a0.w, b[2 * h], b[2 * h + 1]);
          mma(acc[1][2 * np + h], a1.x, a1.y, a1.z, a1.w, b[2 * h], b[2 * h + 1]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) tot[t][n][i] = __fadd_rn(tot[t][n][i], acc[t][n][i]);
    __syncthreads();  // the stage is refilled next round
  }
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int row = 8 * n + 2 * q + (i & 1), e = 16 * (2 * warp + t) + r + 8 * (i >> 1);
        if (row < nrow) logits[size_t(r0 + row) * kE + e] = tot[t][n][i];
      }
}

struct PfArgs {
  const uint8_t* ex;
  const float* gs;
  const bf16* x;  // UP: x rows (gathered by prow), DOWN: h rows (contiguous pairs)
  int ldx;
  const int4* tiles;
  const int* meta;
  const int* prow;
  const int* rpair;
  const float* wts;
  bf16* h;        // UP: out
  bf16* y;        // DOWN: out (unweighted expert rows)
  unsigned* cnt;  // DOWN: [rows][16] combine tickets
  bf16* out;
  const bf16* shared;
  int ldo;
};

template <bool UP>
__global__ void __launch_bounds__(kThreads, 2) k_pf_gemm(PfArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  if (int(blockIdx.y) >= __ldg(a.meta)) return;
  const int4 tl = __ldg(a.tiles + blockIdx.y);
  const int e = tl.x, p0 = tl.y, n = tl.z, bx = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  constexpr int PB = UP ? F::kUpPairB : F::kDnPairB, NC = UP ? kH / 32 : kI / 32;
  const uint8_t* W = a.ex + size_t(e) * kExpertBytes + (UP ? 0 : kUpBytes) + size_t(8 * bx) * PB;
  // this thread's copy jobs: one weight 16 B, (tid < 64) one scale 8 B, one B row piece of 16 B
  const uint8_t* wsrc = W + size_t(tid >> 5) * PB + (tid & 31) * 16;
  const uint8_t* ssrc = W + size_t(tid >> 3) * PB + 2048 + 32 * (tid & 7);
  const int bt = tid >> 2, bp = tid & 3;
  const bool bok = bt < n;
  const bf16* bsrc = UP ? a.x + size_t(bok ? __ldg(a.prow + p0 + bt) : 0) * a.ldx + 8 * bp
                        : a.x + size_t(p0 + (bok ? bt : 0)) * kI + 8 * bp;
  auto load = [&](int c) {
    uint8_t* st = sm + (c % kPfST) * kPfStage;
    const int sc = c >> 2, g = c & 3;
    cp16(st + tid * 16, wsrc + size_t(sc) * F::kSuperB + g * 512);
    if (tid < 64) cp8(st + 4096 + tid * 8, ssrc + size_t(sc) * F::kSuperB + 8 * g);
    cp16(st + 4608 + bt * kPfXS + bp * 16, bsrc + 32 * c, bok);
  };
  const int pr = warp >> 1, th = warp & 1;  // pairs 2pr, 2pr+1 of the CTA's 8; rows 32th … +31 of the tile
  float acc[2][2][4][4];                    // [pair][tile][n8][c]
#pragma unroll
  for (int pp = 0; pp < 2; pp++)
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int nn = 0; nn < 4; nn++) acc[pp][t][nn][0] = acc[pp][t][nn][1] = acc[pp][t][nn][2] = acc[pp][t][nn][3] = 0.f;
#pragma unroll
  for (int c = 0; c < kPfST - 1; c++) {
    load(c);
    cp_commit();
  }
  const uint32_t lrow = uint32_t((32 * th + (lane & 7)) * kPfXS + (lane >> 3) * 16);
#pragma unroll 1
  for (int c = 0; c < NC; c++) {
    cp_wait<kPfST - 2>();
    __syncthreads();
    if (c + kPfST - 1 < NC) load(c + kPfST - 1);
    cp_commit();
    const uint8_t* st = sm + (c % kPfST) * kPfStage;
    uint4 wv[2];
    uint2 sv[2];
#pragma unroll
    for (int pp = 0; pp < 2; pp++) {
      wv[pp] = *reinterpret_cast<const uint4*>(st + (2 * pr + pp) * 512 + lane * 16);
      sv[pp] = *reinterpret_cast<const uint2*>(st + 4096 + (2 * pr + pp) * 64 + 8 * r);
    }
    uint32_t b[4][4];
    const uint32_t sb = smem_u32(st + 4608) + lrow;
#pragma unroll
    for (int nn = 0; nn < 4; nn++) ldsm4(b[nn], sb + nn * 8 * kPfXS);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int pp = 0; pp < 2; pp++) {
        uint32_t a0[4], a1[4];
        F::dq_pair(wv[pp], h ? sv[pp].y : sv[pp].x, h, a0, a1);
#pragma unroll
        for (int nn = 0; nn < 4; nn++) {
          mma4(acc[pp][0][nn], a0, b[nn][2 * h], b[nn][2 * h + 1]);
          mma4(acc[pp][1][nn], a1, b[nn][2 * h], b[nn][2 * h + 1]);
        }
      }
  }
  cp_wait<0>();
  __syncthreads();
  bf16* stg = reinterpret_cast<bf16*>(sm);
  if constexpr (UP) {  // h tile [64 rows][128 inter] staged, then 16-B stores
    const float gg = __ldg(a.gs + 3 * e), gu = __ldg(a.gs + 3 * e + 1);
#pragma unroll
    for (int pp = 0; pp < 2; pp++)
#pragma unroll
      for (int nn = 0; nn < 4; nn++)
#pragma unroll
        for (int c = 0; c < 4; c++) {
          const int tok = 32 * th + 8 * nn + 2 * q + (c & 1), il = 16 * (2 * pr + pp) + r + 8 * (c >> 1);
          stg[tok * 128 + il] = swiglu(bf16r(__fmul_rn(acc[pp][0][nn][c], gg)), bf16r(__fmul_rn(acc[pp][1][nn][c], gu)));
        }
    __syncthreads();
    for (int i = tid; i < kTileP * 16; i += kThreads) {
      const int tok = i >> 4, pc = i & 15;
      if (tok < n)
        *reinterpret_cast<uint4*>(a.h + size_t(p0 + tok) * kI + 128 * bx + 8 * pc) =
            *reinterpret_cast<const uint4*>(stg + tok * 128 + 8 * pc);
    }
  } else {  // y tile [64 rows][256 columns] staged, 16-B stores, then the combine tickets
    __shared__ int crow[kTileP];
    __shared__ int ncomb;
    const float gd = __ldg(a.gs + 3 * e + 2);
#pragma unroll
    for (int pp = 0; pp < 2; pp++)
#pragma unroll
      for (int t = 0; t < 2; t++)
#pragma unroll
        for (int nn = 0; nn < 4; nn++)
#pragma unroll
          for (int c = 0; c < 4; c++) {
            const int tok = 32 * th + 8 * nn + 2 * q + (c & 1), cl = 32 * (2 * pr + pp) + 16 * t + r + 8 * (c >> 1);
            stg[tok * 256 + cl] = __float2bfloat16_rn(__fmul_rn(acc[pp][t][nn][c], gd));
          }
    if (tid == 0) ncomb = 0;
    __syncthreads();
    for (int i = tid; i < kTileP * 32; i += kThreads) {
      const int tok = i >> 5, pc = i & 31;
      if (tok < n)
        *reinterpret_cast<uint4*>(a.y + size_t(p0 + tok) * kH + 256 * bx + 8 * pc) =
            *reinterpret_cast<const uint4*>(stg + tok * 256 + 8 * pc);
    }
    __threadfence();
    __syncthreads();
    if (tid < n) {
      const int row = __ldg(a.prow + p0 + tid);
      if (atomicAdd(&a.cnt[row * kPfCB + bx], 1u) == kTopK - 1) crow[atomicAdd(&ncomb, 1)] = row;
    }
    __syncthreads();
    const int nc = ncomb;
    if (nc) __threadfence();
    for (int i = warp; i < nc; i += kThreads / 32) {  // a row's 8 slots in slot order, 256 columns (8 a lane)
      const int row = crow[i], col = 256 * bx + 8 * lane;
      float s[8] = {};
#pragma unroll
      for (int k = 0; k < kTopK; k++) {
        const int pr2 = __ldcg(a.rpair + row * kTopK + k);
        const float wk = __ldcg(a.wts + row * kTopK + k);
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.y + size_t(pr2) * kH + col));
        const bf16* vb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
        for (int z = 0; z < 8; z++) s[z] = __fadd_rn(s[z], __fmul_rn(wk, bf(vb[z])));
      }
      uint4 o;
      bf16* ob = reinterpret_cast<bf16*>(&o);
      if (a.shared) {
        const uint4 sv = *reinterpret_cast<const uint4*>(a.shared + size_t(row) * a.ldo + col);
        const bf16* sb = reinterpret_cast<const bf16*>(&sv);
#pragma unroll
        for (int z = 0; z < 8; z++) ob[z] = __float2bfloat16_rn(bf(__float2bfloat16_rn(s[z])) + bf(sb[z]));
      } else {
#pragma unroll
        for (int z = 0; z < 8; z++) ob[z] = __float2bfloat16_rn(s[z]);
      }
      *reinterpret_cast<uint4*>(a.out + size_t(row) * a.ldo + col) = o;
      if (lane == 0) a.cnt[row * kPfCB + bx] = 0;
    }
  }
}

// ---- pack kernels ----------------------------------------------------------------------------------------------------
__global__ void k_set_gs(float* gs, float g0, float g1, float g2) {
  gs[0] = g0 * F::kLift;
  gs[1] = g1 * F::kLift;
  gs[2] = g2 * F::kLift;
}
// router bf16 [288][4096] → A fragments rt[tile][ks][lane] = {(r, 2q), (r+8, 2q), (r, 2q+8), (r+8, 2q+8)} pairs
__global__ void k_pack_router(const bf16* __restrict__ w, uint4* rt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kRT * (kH / 16) * 32) return;
  const int lane = i & 31, ks = (i >> 5) % (kH / 16), t = i / (32 * (kH / 16)), r = lane >> 2, q = lane & 3;
  const uint32_t* row0 = reinterpret_cast<const uint32_t*>(w + size_t(16 * t + r) * kH + 16 * ks + 2 * q);
  const uint32_t* row8 = reinterpret_cast<const uint32_t*>(w + size_t(16 * t + r + 8) * kH + 16 * ks + 2 * q);
  rt[i] = make_uint4(row0[0], row8[0], row0[4], row8[4]);
}

int g_nsm = 0;
cudaEvent_t* g_prof = nullptr;  // tests: moe_prefill_prof
template <typename T>
T* dalloc(size_t n, cudaStream_t s, bool zero = false) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  if (zero) CUDA_CHECK(cudaMemsetAsync(p, 0, n * sizeof(T), s));
  return p;
}
}  // namespace

// ---- host ------------------------------------------------------------------------------------------------------------
MoeW* moe_alloc() {
  auto* w = new MoeW;
  CUDA_CHECK(cudaMalloc(&w->ex, size_t(kE) * kExpertBytes));
  CUDA_CHECK(cudaMalloc(&w->gs, size_t(kE) * 3 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&w->rt, kRouterBytes));
  CUDA_CHECK(cudaMalloc(&w->bias, kE * sizeof(float)));
  return w;
}
void moe_free(MoeW* w) {
  if (!w) return;
  cudaFree(w->ex);
  cudaFree(w->gs);
  cudaFree(w->rt);
  cudaFree(w->bias);
  delete w;
}
void moe_pack_expert(MoeW* w, int e, const ExpertSrc& src, cudaStream_t s) {
  F::PackSrc a{src, w->ex + size_t(e) * kExpertBytes};
  const int n = F::pack_threads();
  F::k_pack<<<cdiv(n, 256), 256, 0, s>>>(a);
  k_set_gs<<<1, 1, 0, s>>>(w->gs + 3 * e, src.g_gate, src.g_up, src.g_down);
  CUDA_CHECK(cudaGetLastError());
}
void moe_set_router(MoeW* w, const bf16* router, const float* bias, cudaStream_t s) {
  k_pack_router<<<cdiv(kRT * (kH / 16) * 32, 256), 256, 0, s>>>(router, w->rt);
  CUDA_CHECK(cudaMemcpyAsync(w->bias, bias, kE * sizeof(float), cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaGetLastError());
}

MoeScratch* moe_scratch(int max_pf_rows, cudaStream_t s) {
  auto* sc = new MoeScratch;
  if (!g_nsm) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaFuncSetAttribute(k_pf_gemm<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_pf_gemm<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmem));
  }
  int occ = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_dec, kThreads, 0));
  sc->nblk_dec = std::max(1, std::min(occ, 2)) * g_nsm;
  sc->P = dalloc<DecPlan>(1, s, true);
  sc->S = dalloc<DecSync>(1, s, true);
  sc->rpart = dalloc<float>(size_t(kRP) * kDecMax * kE, s);
  sc->dlogits = dalloc<float>(size_t(kDecMax) * kE, s);
  sc->xf = dalloc<bf16>(size_t(kDecMax) * kH, s);
  sc->hf = dalloc<bf16>(size_t(kMaxPairsD) * kI, s);
  sc->dy = dalloc<bf16>(size_t(kMaxPairsD) * kH, s);
  const int P = std::max(64, (max_pf_rows + 63) / 64 * 64), nb = P / 64, pairs = P * kTopK;
  sc->max_pf = P;
  sc->plogits = dalloc<float>(size_t(P) * kE, s);
  sc->pw = dalloc<float>(size_t(pairs), s);
  sc->pids = dalloc<int>(size_t(pairs), s);
  sc->bmsk = dalloc<unsigned long long>(size_t(nb) * kE, s, true);
  sc->bbase = dalloc<int>(size_t(nb) * kE, s);
  sc->eoff = dalloc<int>(kE, s);
  sc->tiles = dalloc<int4>(size_t(kE) + pairs / kTileP, s);
  sc->meta = dalloc<int>(4, s, true);
  sc->prow = dalloc<int>(pairs, s);
  sc->rpair = dalloc<int>(pairs, s);
  sc->ph = dalloc<bf16>(size_t(pairs) * kI, s);
  sc->py = dalloc<bf16>(size_t(pairs) * kH, s);
  sc->pcnt = dalloc<unsigned>(size_t(P) * kPfCB, s, true);
  return sc;
}
void moe_scratch_free(MoeScratch* sc) {
  if (!sc) return;
  void* ps[] = {sc->P, sc->S, sc->rpart, sc->dlogits, sc->xf, sc->hf, sc->dy, sc->plogits, sc->pw, sc->pids,
                sc->bmsk, sc->bbase, sc->eoff, sc->tiles, sc->meta, sc->prow, sc->rpair, sc->ph, sc->py, sc->pcnt};
  for (void* p : ps) cudaFree(p);
  delete sc;
}

void moe_forward(const MoeW* w, MoeScratch* sc, Kind kind, const bf16* x, int ldx, int M, bf16* out, int ldo,
                 const bf16* shared, int* ids, float* wts, cudaStream_t s) {
  if (M <= 0) return;
  sc->last_kind = kind;
  sc->last_M = M;
  if (kind == kDec) {
    if (M > kDecMax) qlog::fail("moe", "kDec M %d > %d", M, kDecMax);
    DecArgs a{w->ex, w->gs, w->rt, w->bias, x, ldx, M, ldo, out, shared, ids, wts,
              sc->rpart, sc->dlogits, sc->xf, sc->hf, sc->dy, sc->P, sc->S};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(sc->nblk_dec);
    cfg.blockDim = dim3(kThreads);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dec, a));
    return;
  }
  if (ldx % 8 || ldo % 8) qlog::fail("moe", "prefill needs 16-B aligned rows (ldx %d, ldo %d)", ldx, ldo);
  for (int r0 = 0; r0 < M; r0 += sc->max_pf) {
    const int m = std::min(sc->max_pf, M - r0), nb = (m + 63) / 64, tb = kE + m * kTopK / kTileP + 1;
    const bf16* xr = x + size_t(r0) * ldx;
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[0], s));
    CUDA_CHECK(cudaMemsetAsync(sc->bmsk, 0, size_t(nb) * kE * sizeof(unsigned long long), s));
    k_pf_router<<<cdiv(m, kPrRows), 288, 0, s>>>(w->rt, xr, ldx, m, sc->plogits);
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[4], s));
    k_pf_topk<<<cdiv(m, 8), 256, 0, s>>>(sc->plogits, w->bias, m, sc->pids, sc->pw, sc->bmsk,
                                         ids ? ids + size_t(r0) * kTopK : nullptr, wts ? wts + size_t(r0) * kTopK : nullptr);
    k_pf_scan<<<1, 320, 0, s>>>(sc->bmsk, nb, sc->bbase, sc->eoff, sc->tiles, sc->meta);
    k_pf_place<<<cdiv(m * kTopK, 256), 256, 0, s>>>(sc->pids, sc->bmsk, sc->bbase, sc->eoff, m, sc->prow, sc->rpair);
    PfArgs a{w->ex, w->gs, xr, ldx, sc->tiles, sc->meta, sc->prow, sc->rpair, sc->pw, sc->ph, sc->py, sc->pcnt,
             out + size_t(r0) * ldo, shared ? shared + size_t(r0) * ldo : nullptr, ldo};
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[1], s));
    k_pf_gemm<true><<<dim3(kI / 128, tb), kThreads, kPfSmem, s>>>(a);
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[2], s));
    a.x = sc->ph;
    k_pf_gemm<false><<<dim3(kH / 256, tb), kThreads, kPfSmem, s>>>(a);
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[3], s));
  }
  CUDA_CHECK(cudaGetLastError());
}

void moe_prefill_prof(const MoeW* w, MoeScratch* sc, const bf16* x, int M, bf16* out, float ms[4], cudaStream_t s) {
  if (M > sc->max_pf) qlog::fail("moe", "prof: one pass only (M %d > %d)", M, sc->max_pf);
  cudaEvent_t ev[5];
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
  g_prof = ev;
  moe_forward(w, sc, kPrefill, x, kH, M, out, kH, nullptr, nullptr, nullptr, s);
  g_prof = nullptr;
  CUDA_CHECK(cudaEventSynchronize(ev[3]));
  for (int i = 0; i < 3; i++) CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
  CUDA_CHECK(cudaEventElapsedTime(&ms[3], ev[0], ev[4]));  // the router GEMM alone (part of ms[0])
  for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
}

const float* moe_last_logits(const MoeScratch* sc) { return sc->last_kind == kDec ? sc->dlogits : sc->plogits; }
void moe_last_phases(const MoeScratch* sc, double us[5], cudaStream_t s) {
  unsigned long long t[6];
  CUDA_CHECK(cudaMemcpyAsync(t, sc->S->ts, sizeof t, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  const int order[5] = {4, 5, 1, 2, 3};
  for (int i = 0; i < 5; i++) us[i] = (double(t[order[i]]) - double(t[0])) * 1e-3;
}
int moe_last_distinct(const MoeScratch* sc, cudaStream_t s) {
  int v = 0;
  if (sc->last_kind == kDec) CUDA_CHECK(cudaMemcpyAsync(&v, &sc->P->ndist, sizeof(int), cudaMemcpyDeviceToHost, s));
  else CUDA_CHECK(cudaMemcpyAsync(&v, sc->meta + 1, sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return v;
}

}  // namespace glm53f::moe
