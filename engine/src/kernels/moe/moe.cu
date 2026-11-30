// moe.cu — GLM-5.3-Flash routed MoE (contract and math: moe.h). Skeleton × format policy: the regime kernels below
// (persistent decode/mid launch, prefill tiles, routing, combine) see the weights through a policy — fmt_nvfp4.cuh
// (W4A16: super-chunk loads, dq_pair, global-scale lift) or fmt_nvfp4_a4.cuh (W4A4: the same super-chunk grid read as
// mxf4nvf4 fragments, activation quantization); both share the queue, routing, plan and combine.
//
// kDec (M ≤ 128): k_dec<A4>, one persistent launch of resident warps on one integer queue —
//   router items   (tile of 16 experts, K part of 128, row group of 32): bf16 router fragments × x rows (mma, fp32),
//                  fp32 partials; the last part of a (tile, row group) adds the 32 partials in part order → logits.
//                  Tile 0's items also write x for the gate/up items: B-fragment order (W4A16) or NVFP4 rows (W4A4).
//   tail items     (4 rows): sigmoid / bias / top-8 / renormalise ×2.5, expert row masks; the last tail item builds the
//                  plan in one warp (experts by id, rows ascending, row groups of 16, combine slots = the row's experts
//                  in id order) and releases plan_ready.
//   gate/up items  (row group G, pair i): T0 = gate rows 16i…, T1 = up rows 16i… over K 4096 (32 super-chunks, two in
//                  flight), h = SwiGLU of the pair in registers → hf (W4A16) / NVFP4 h rows (W4A4); counts gdone[G].
//   down items     (row group G, pair j): weights of the first two super-chunks requested, then wait gdone[G] = 64;
//                  y = bf16(acc · α_d) → y; per (row, 32-column block) ticket: the 8th pair's item sums the row's
//                  8 pairs in combine-slot order (+ shared) → out.
//   Items wait only on earlier items (queue order) and every warp is resident — no deadlock; no CTA barrier inside the
//   loop. The last warp out resets every counter (graph replays need no memset). PDL: router weights before
//   griddepcontrol.wait, launch_dependents at entry.
// kPrefill: k_pf_router → k_pf_topk → k_pf_scan → k_pf_place → (W4A4: k_pf_xquant → k_pf_a4<up> → k_pf_a4<down +
//   ordered-chain combine>; W4A16: k_pf_gemm<up> → k_pf_gemm<down + combine>), in passes of ≤ max_pf_rows rows.
//   Tiles of 256 weight rows (8 pairs) × 64 rows of one expert, 8 warps (2 pairs × 32 rows each), cp.async rings
//   (W4A4: 3 stages of one k64 step; W4A16: 4 stages of 2 k16 steps), 2 CTAs an SM; an expert's tiles are neighbours
//   in launch order (weights shared through L2).
// Both paths compute every element with the same MMA chain over K in k order (and the router's 32-part fold) and the
// same combine fold, so their bits agree row by row (moe.h).
// Patches (patches.def, all bitwise the base): P610 moe_pf_t128 prefill tiles of 128 rows · P611 moe_scale4 the W4A4
// experts' scales compressed (fmt_nvfp4_a4.cuh cs, load-time layout, read by every kernel) · P612 moe_dec_route kDec
// routing tail a row an item, no pair → slot pass in the plan, y by (row, combine slot) · P613 moe_pf_router2 prefill
// router 64-row CTAs + the x quantization fused · P614 moe_pf_hg (with P610) h rows in 128-pair groups by k step (the
// down tile's 4-KB / 512-B stage loads contiguous).
#include <algorithm>
#include <cstring>
#include <vector>

#include "kernels/moe/moe.h"
#include "kernels/moe/fmt_nvfp4.cuh"
#include "kernels/moe/fmt_nvfp4_a4.cuh"
#include "core/log.h"
#include "model/patches.h"

namespace glm53f::moe {

namespace {
namespace F = nvfp4;
namespace F4 = nvfp4a4;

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
constexpr double kPoolFrac = 0.02;    // P611 escape pool room while packing (fraction of the super-chunks)

struct DecPlan {
  int ngrp, npair, ndist, pad;
  int4 grp[kMaxGrpD];      // (expert, first pair, rows, -)
  int prow[kMaxPairsD];    // row of a pair (pairs by expert id, rows ascending)
  int rpair[kMaxPairsD];   // [row][combine slot] → pair (combine slots: the row's experts in id order)
  int ids[kMaxPairsD];     // [row][slot] expert
  float wts[kMaxPairsD];   // [row][slot] weight (routing slots: argmax rounds)
  float cw[kMaxPairsD];    // [row][combine slot] weight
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
  unsigned long long ts[8];    // %globaltimer: start, plan ready, last gate/up item, last warp out, logits, tail,
                               // tail item 0 started, tail item 0 routed (tests)
  alignas(128) unsigned ready2;  // P612: plan ready on a line of its own (polled by the waiting gate/up warps)
  unsigned pad2[31];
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
  // fmt_nvfp4_a4: quantized rows of x / h (row-major e2m1, ue4m3 per 16), per-expert {αg, αu, αd, gs2, 1/gs2},
  // gate/up quantization gs1 = 1 / input_scale and 1 / gs1
  uint8_t *xq, *xs, *hq, *hs;
  const float* ga4;
  float gs1, rgs1;
  int fast;  // P612 moe_dec_route
  const uint8_t* pool;  // P611: the escape pool (expert blocks in the cs layout)
};
}  // namespace

struct MoeW {
  Fmt fmt = kW4A16;
  uint8_t* ex = nullptr;   // [288][kExpertBytes]
  float* gs = nullptr;     // [288][3] weight_scale_2: × 128 (W4A16, the dequant lift) or as stored (W4A4)
  float* ga4 = nullptr;    // W4A4 [288][8]: αg = gs_g · a1, αu = gs_u · a1, αd = gs_d · a2[e], gs2 = 1 / a2[e], 1 / gs2
  float a1 = 1.f, gs1 = 1.f, rgs1 = 1.f;  // W4A4 gate/up input_scale (one for all experts), 1 / a1, 1 / (1 / a1)
  uint4* rt = nullptr;     // router A fragments [18 tiles][256 k-steps][32 lanes]
  float* bias = nullptr;   // [288]
  // P611 moe_scale4 (W4A4, chosen at moe_alloc): expert blocks in the cs layout (fmt_nvfp4_a4.cuh), the escape pool
  bool cs = false;
  uint8_t* pool = nullptr;   // [cap][256 B]
  unsigned* pcnt = nullptr;  // device [0] blocks taken, [1] overflows
  unsigned cap = 0;
  uint8_t* flag = nullptr;   // pack scratch: escape flags of one expert's super-chunks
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
  // fmt_nvfp4_a4
  uint8_t *dxq = nullptr, *dxs = nullptr, *dhq = nullptr, *dhs = nullptr;  // kDec rows / pairs
  uint8_t *pxq = nullptr, *pxs = nullptr, *phq = nullptr, *phs = nullptr;  // kPrefill rows / pairs
  int* pslot = nullptr;                // [pairs] combine slot of a pair
  float* pcw = nullptr;                // [rows][combine slot] weight
  float* run = nullptr;                // [rows][4096] running combine sums (ordered chains)
  unsigned* cst = nullptr;             // [rows][16][4] chain states (zero between calls)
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
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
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
__device__ __forceinline__ void route_row_b(const float* lrow, const float (&bv)[9], int lane, int& id_out, float& w_out) {
  float s[9], c[9];
#pragma unroll
  for (int i = 0; i < 9; i++) {
    const int e = 32 * i + lane;
    float v = 1.0f / (1.0f + __expf(-__ldcg(lrow + e)));
    if (isnan(v) || isinf(v)) v = 0.f;
    s[i] = v;
    c[i] = __fadd_rn(v, bv[i]);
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
__device__ __forceinline__ void route_row(const float* lrow, const float* bias, int lane, int& id_out, float& w_out) {
  float bv[9];
#pragma unroll
  for (int i = 0; i < 9; i++) bv[i] = __ldg(bias + 32 * i + lane);
  route_row_b(lrow, bv, lane, id_out, w_out);
}

// ---- kDec: router item ----------------------------------------------------------------------------------------------
template <int NB, bool A4>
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
  if (A4 && t == 0) {  // x → NVFP4 rows for the gate/up items: k-step j = one 16-k block, lane q holds 4 of its values
#pragma unroll
    for (int n = 0; n < NB; n++) {
      const int row = r0 + 8 * n + r;
#pragma unroll
      for (int j = 0; j < kRKS; j++) {
        const float v0 = bf16_lo(bw[n][j][0]), v1 = bf16_hi(bw[n][j][0]), v2 = bf16_lo(bw[n][j][1]),
                    v3 = bf16_hi(bw[n][j][1]);
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
        am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
        float os;
        const uint32_t sb = F4::block_scale(am, a.gs1, a.rgs1, os);
        const int kb = p * kRKS + j;  // 16-k block
        if (row < M) {
          uint8_t* xr = a.xq + size_t(row) * (kH / 2) + 8 * kb;
          xr[q] = uint8_t(F4::e2m1x2(v0, v1, os));      // k 2q, 2q+1
          xr[4 + q] = uint8_t(F4::e2m1x2(v2, v3, os));  // k 2q+8, 2q+9
          if (q == 0) a.xs[size_t(row) * (kH / 16) + kb] = uint8_t(sb);
        }
      }
    }
  }
  if (!A4 && t == 0)  // x → B-fragment order for the gate/up items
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
  if (!a.fast)
  for (int idx = lane; idx < M * kTopK; idx += 32) {  // combine slot (the expert's rank by id in the row) → pair
    const int row = idx / kTopK, e = __ldcg(&P->ids[idx]);
    int rank = 0, pos = 0;
#pragma unroll
    for (int w = 0; w < kDecMax / 32; w++)
      if (w < (row >> 5)) rank += __popc(__ldcg(&a.S->msk[e][w]));
    rank += __popc(__ldcg(&a.S->msk[e][row >> 5]) & ((1u << (row & 31)) - 1u));
#pragma unroll
    for (int j = 0; j < kTopK; j++) pos += __ldcg(&P->ids[row * kTopK + j]) < e;
    P->rpair[row * kTopK + pos] = __ldcg(&P->eoff[e]) + rank;
    P->cw[row * kTopK + pos] = __ldcg(&P->wts[idx]);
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
    atomicExch(a.fast ? &a.S->ready2 : &a.S->plan_ready, 1u);
  }
}

// tail item: rows 4·ti … 4·ti + 3
// P612 (a.fast): one row an item, the bias loaded before the wait, and the row's combine slots (pos = the expert's rank
// by id among the row's 8) and combine weights written here — the plan then has no pair → slot pass, and the down items
// store y by (row, pos)
__device__ __forceinline__ void dec_tail_fast(const DecArgs& a, int row, int lane, int ntail) {
  float bv[9];
#pragma unroll
  for (int i = 0; i < 9; i++) bv[i] = __ldg(a.bias + 32 * i + lane);
  wait_ge(&a.S->rgdone[row / kRG], kRT, lane);
  __threadfence();
  if (row == 0 && lane == 0) a.S->ts[6] = gtime();
  int id;
  float w;
  route_row_b(a.logits + size_t(row) * kE, bv, lane, id, w);
  int pos = 0;
#pragma unroll
  for (int j = 0; j < kTopK; j++) pos += __shfl_sync(~0u, id, j) < id;
  if (lane < kTopK) {
    a.P->ids[row * kTopK + lane] = id;
    a.P->wts[row * kTopK + lane] = w;
    a.P->cw[row * kTopK + pos] = w;
    if (a.ids_out) a.ids_out[row * kTopK + lane] = id;
    if (a.w_out) a.w_out[row * kTopK + lane] = w;
    atomicOr(&a.S->msk[id][row >> 5], 1u << (row & 31));
  }
  if (row == 0 && lane == 0) a.S->ts[7] = gtime();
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
__device__ __forceinline__ void dec_tail(const DecArgs& a, int ti, int lane, int ntail) {
  if (a.fast) return dec_tail_fast(a, ti, lane, ntail);
  const int M = a.M, r0 = 4 * ti;
  wait_ge(&a.S->rgdone[r0 / kRG], kRT, lane);
  __threadfence();
  if (ti == 0 && lane == 0) a.S->ts[6] = gtime();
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
  if (ti == 0 && lane == 0) a.S->ts[7] = gtime();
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
  uint32_t nw;  // P611: the lane's nibble word and the super-chunk's slots (s is built from them at use)
  uint4 sl;
};
__device__ __forceinline__ uint32_t ld_stream4(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
// P611: one pair's compressed view (fmt_nvfp4_a4.cuh cs): codes, nibble words, slots of its super-chunks; the header's
// bases of this lane's rows, escape bitmap and first pool block (read at the first use)
struct PairCS {
  const uint8_t *codes, *nib, *sl, *hdr, *pool;
  int w;  // the lane's word index 16·(t >> 1) + 2g + (t & 1)
  uint32_t blo, bhi, bm, b0;
  bool hv;
};
__device__ __forceinline__ PairCS pair_cs(const uint8_t* blk, const uint8_t* pool, bool up, int pair, int lane) {
  namespace C = nvfp4a4::cs;
  const int nsc = up ? F::kUpSC : F::kDnSC, g = lane >> 2, t = lane & 3;
  PairCS P;
  P.codes = blk + (up ? C::kUC : C::kDC) + size_t(pair) * nsc * 2048;
  P.nib = blk + (up ? C::kUN : C::kDN) + size_t(pair) * nsc * 128;
  P.sl = blk + (up ? C::kUS : C::kDS) + size_t(pair) * nsc * 16;
  P.hdr = blk + (up ? C::kUH : C::kDH) + size_t(pair) * 48;
  P.pool = pool;
  P.w = 16 * (t >> 1) + 2 * g + (t & 1);
  P.hv = false;
  return P;
}
__device__ __forceinline__ void pair_cs_hdr(PairCS& P) {
  const uint32_t b = __ldg(reinterpret_cast<const uint16_t*>(P.hdr) + (P.w & 15));
  P.blo = b & 255u, P.bhi = b >> 8;
  P.bm = __ldg(reinterpret_cast<const uint32_t*>(P.hdr + 32));
  P.b0 = __ldg(reinterpret_cast<const uint32_t*>(P.hdr + 36));
  P.hv = true;
}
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
// P611: four 512-B code requests, one 128-B nibble request, the 16-B slots (one request, every lane the same)
__device__ __forceinline__ void super_load_cs(Super& d, const PairCS& P, int sc, int lane) {
#pragma unroll
  for (int g = 0; g < 4; g++) d.w[g] = ld_stream(P.codes + size_t(sc) * 2048 + g * 512 + lane * 16);
  d.nw = ld_stream4(P.nib + size_t(sc) * 128 + 4 * P.w);
  d.sl = ld_stream(P.sl + size_t(sc) * 16);
}
// P611: the expanded scale words of a loaded super-chunk (the header read at the first use; an escaped super-chunk's
// words from the pool — a dependent load, rare)
__device__ __forceinline__ void super_scales_cs(Super& d, PairCS& P, int sc, int lane) {
  namespace C = nvfp4a4::cs;
  if (!P.hv) pair_cs_hdr(P);
  if ((P.bm >> sc) & 1u) {
    const uint32_t b = P.b0 + __popc(P.bm & ((1u << sc) - 1u));
    d.s = ld_stream8(P.pool + size_t(b) * 256 + 8 * lane);
    return;
  }
  d.s.x = C::patch(C::expand(d.nw, 0, P.blo), d.sl, P.w, 0);
  d.s.y = C::patch(C::expand(d.nw, 1, P.bhi), d.sl, P.w, 1);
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

// ---- fmt_nvfp4_a4 decode chain: a super-chunk = two k64 steps; B = the rows' e2m1 bytes + ue4m3 scales -------------
template <int NB>
struct BA4 {             // a super-chunk's B operands of NB n8 row tiles
  uint32_t b[NB][2][2];  // [n8][kk][b0, b1]
  uint32_t s[NB][2];     // [n8][kk] sfb
};
// B rows src[n] (e2m1 bytes, K/2 a row) / ssrc[n] (scales, K/16 a row): lane (g, t) of row g
template <int NB>
__device__ __forceinline__ void ldb_a4(BA4<NB>& d, const uint8_t* const (&src)[NB], const uint8_t* const (&ssrc)[NB],
                                       int sc, int lane) {
  const int t = lane & 3;
#pragma unroll
  for (int n = 0; n < NB; n++)
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int j = 2 * sc + kk;
      d.b[n][kk][0] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(src[n] + 32 * j + 4 * t)) : 0u;
      d.b[n][kk][1] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(src[n] + 32 * j + 16 + 4 * t)) : 0u;
      d.s[n][kk] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(ssrc[n] + 4 * j)) : 0u;
    }
}
template <int NB>
__device__ __forceinline__ void super_mma_a4(const Super& c, const BA4<NB>& b, float (&acc)[2][NB][4], int lane) {
#pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    uint32_t sfa[2];
#pragma unroll
    for (int T = 0; T < 2; T++) {  // lane (g, 2kk + T) holds rows g / g+8 of tile T at step kk
      const int src = (lane & 28) | (2 * kk + T);
      const uint32_t w0 = __shfl_sync(~0u, c.s.x, src), w1 = __shfl_sync(~0u, c.s.y, src);
      sfa[T] = (lane & 1) ? w1 : w0;
    }
#pragma unroll
    for (int n = 0; n < NB; n++) {
      F4::mma(acc[0][n], c.w[2 * kk], b.b[n][kk][0], b.b[n][kk][1], sfa[0], b.s[n][kk]);
      F4::mma(acc[1][n], c.w[2 * kk + 1], b.b[n][kk][0], b.b[n][kk][1], sfa[1], b.s[n][kk]);
    }
  }
}
template <int NB, int NSC, bool CS>
__device__ __forceinline__ void pair_chain_a4(const uint8_t* W, PairCS& P, Super& c0, Super& c1,
                                              const uint8_t* const (&src)[NB], const uint8_t* const (&ssrc)[NB], int lane,
                                              float (&acc)[2][NB][4]) {
  BA4<NB> b0, b1;
  ldb_a4<NB>(b0, src, ssrc, 0, lane);
  ldb_a4<NB>(b1, src, ssrc, 1, lane);
#pragma unroll 1
  for (int sc = 0; sc < NSC; sc += 2) {
    if constexpr (CS) super_scales_cs(c0, P, sc, lane);
    super_mma_a4<NB>(c0, b0, acc, lane);
    if (sc + 2 < NSC) {
      if constexpr (CS) super_load_cs(c0, P, sc + 2, lane);
      else super_load(c0, W + size_t(sc + 2) * F::kSuperB, lane);
      ldb_a4<NB>(b0, src, ssrc, sc + 2, lane);
    }
    if constexpr (CS) super_scales_cs(c1, P, sc + 1, lane);
    super_mma_a4<NB>(c1, b1, acc, lane);
    if (sc + 3 < NSC) {
      if constexpr (CS) super_load_cs(c1, P, sc + 3, lane);
      else super_load(c1, W + size_t(sc + 3) * F::kSuperB, lane);
      ldb_a4<NB>(b1, src, ssrc, sc + 3, lane);
    }
  }
}
// h of a gate/up pair-tile (16 inter = one 16-k block of the down input) → NVFP4: lane (r, q) holds inter r (v0) and
// r + 8 (v1) of one row; the block maximum over the 8 r lanes, codes paired with lane r ^ 1 into bytes
__device__ __forceinline__ void quant_h16(float v0, float v1, float gs, float rgs, int lane, bool ok, uint8_t* hrow,
                                          uint8_t* hsrow, int blk) {
  float am = fmaxf(fabsf(v0), fabsf(v1));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 4));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 8));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 16));
  float os;
  const uint32_t sb = F4::block_scale(am, gs, rgs, os);
  const float p0 = __shfl_xor_sync(~0u, v0, 4), p1 = __shfl_xor_sync(~0u, v1, 4);
  const int r = lane >> 2;
  if (ok && !(r & 1)) {
    hrow[8 * blk + (r >> 1)] = uint8_t(F4::e2m1x2(v0, p0, os));
    hrow[8 * blk + 4 + (r >> 1)] = uint8_t(F4::e2m1x2(v1, p1, os));
    if (r == 0) hsrow[blk] = uint8_t(sb);
  }
}

// ---- kDec: gate/up item (row group G, pair i) ----------------------------------------------------------------------
template <int NB, bool A4, bool CS>
__device__ void dec_up(const DecArgs& a, int G, int i, int lane) {
  const int r = lane >> 2, q = lane & 3;
  const int4 gr = __ldcg(&a.P->grp[G]);
  const int e = gr.x, p0 = gr.y, n = gr.z;
  const uint8_t* W = a.ex + size_t(e) * kExpertBytes + size_t(i) * F::kUpPairB;
  PairCS PC;
  Super c0, c1;
  if constexpr (CS) {
    PC = pair_cs(a.ex + size_t(e) * F4::cs::kExpert, a.pool, true, i, lane);
    super_load_cs(c0, PC, 0, lane);
    super_load_cs(c1, PC, 1, lane);
  } else {
    super_load(c0, W, lane);
    super_load(c1, W + F::kSuperB, lane);
  }
  float acc[2][NB][4];
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int nn = 0; nn < NB; nn++) acc[t][nn][0] = acc[t][nn][1] = acc[t][nn][2] = acc[t][nn][3] = 0.f;
  if constexpr (A4) {
    const uint8_t *src[NB], *ssrc[NB];
#pragma unroll
    for (int nn = 0; nn < NB; nn++) {
      const int tg = 8 * nn + r;
      const size_t row = tg < n ? size_t(__ldcg(&a.P->prow[p0 + tg])) : 0;
      src[nn] = tg < n ? a.xq + row * (kH / 2) : nullptr;
      ssrc[nn] = a.xs + row * (kH / 16);
    }
    pair_chain_a4<NB, F::kUpSC, CS>(W, PC, c0, c1, src, ssrc, lane, acc);
    const float ag = __ldg(a.ga4 + 8 * e), au = __ldg(a.ga4 + 8 * e + 1);
    const float gs2 = __ldg(a.ga4 + 8 * e + 3), rgs2 = __ldg(a.ga4 + 8 * e + 4);
#pragma unroll
    for (int nn = 0; nn < NB; nn++)
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {  // row 8nn + 2q + cc: inter 16i + r (c = cc) and 16i + r + 8 (c = cc + 2)
        const int tg = 8 * nn + 2 * q + cc;
        const float v0 = bf(swiglu(bf16r(__fmul_rn(acc[0][nn][cc], ag)), bf16r(__fmul_rn(acc[1][nn][cc], au))));
        const float v1 = bf(swiglu(bf16r(__fmul_rn(acc[0][nn][cc + 2], ag)), bf16r(__fmul_rn(acc[1][nn][cc + 2], au))));
        const size_t pr = size_t(p0 + (tg < n ? tg : 0));
        quant_h16(v0, v1, gs2, rgs2, lane, tg < n, a.hq + pr * (kI / 2), a.hs + pr * (kI / 16), i);
      }
  } else {
    const bf16* src[NB];
#pragma unroll
    for (int nn = 0; nn < NB; nn++) {
      const int tg = 8 * nn + r;
      src[nn] = tg < n ? a.xf + size_t(__ldcg(&a.P->prow[p0 + tg])) * kH : nullptr;
    }
    pair_chain<NB, F::kUpSC>(W, c0, c1, src, lane, acc);
    const float gg = __ldg(a.gs + 3 * e), gu = __ldg(a.gs + 3 * e + 1);
#pragma unroll
    for (int nn = 0; nn < NB; nn++)
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const int tg = 8 * nn + 2 * q + (c & 1);
        if (tg < n) {
          const int inter = 16 * i + r + 8 * (c >> 1);
          a.hf[size_t(p0 + tg) * kI + frag_off(inter)] =
              swiglu(bf16r(__fmul_rn(acc[0][nn][c], gg)), bf16r(__fmul_rn(acc[1][nn][c], gu)));
        }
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
template <int NB, bool A4, bool CS>
__device__ void dec_down(const DecArgs& a, int G, int j, int lane) {
  const int r = lane >> 2, q = lane & 3;
  const int4 gr = __ldcg(&a.P->grp[G]);
  const int e = gr.x, p0 = gr.y, n = gr.z;
  const uint8_t* W = a.ex + size_t(e) * kExpertBytes + kUpBytes + size_t(j) * F::kDnPairB;
  PairCS PC;
  Super c0, c1;
  if constexpr (CS) {  // before the wait
    PC = pair_cs(a.ex + size_t(e) * F4::cs::kExpert, a.pool, false, j, lane);
    super_load_cs(c0, PC, 0, lane);
    super_load_cs(c1, PC, 1, lane);
  } else {
    super_load(c0, W, lane);  // before the wait
    super_load(c1, W + F::kSuperB, lane);
  }
  int rowL = 0, posL = 0;  // P612: lane < n: the row of pair p0 + lane and the expert's combine slot in it
  if (a.fast && lane < n) {
    rowL = __ldcg(&a.P->prow[p0 + lane]);
    const int4 i0 = __ldcg(reinterpret_cast<const int4*>(a.P->ids + rowL * kTopK));
    const int4 i1 = __ldcg(reinterpret_cast<const int4*>(a.P->ids + rowL * kTopK) + 1);
    posL = (i0.x < e) + (i0.y < e) + (i0.z < e) + (i0.w < e) + (i1.x < e) + (i1.y < e) + (i1.z < e) + (i1.w < e);
  }
  wait_ge(&a.S->gdone[G], F::kUpPairs, lane);
  __threadfence();
  float acc[2][NB][4];
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int nn = 0; nn < NB; nn++) acc[t][nn][0] = acc[t][nn][1] = acc[t][nn][2] = acc[t][nn][3] = 0.f;
  float gd;
  if constexpr (A4) {
    const uint8_t *src[NB], *ssrc[NB];
#pragma unroll
    for (int nn = 0; nn < NB; nn++) {
      const int tg = 8 * nn + r;
      const size_t pr = size_t(p0 + (tg < n ? tg : 0));
      src[nn] = tg < n ? a.hq + pr * (kI / 2) : nullptr;
      ssrc[nn] = a.hs + pr * (kI / 16);
    }
    pair_chain_a4<NB, F::kDnSC, CS>(W, PC, c0, c1, src, ssrc, lane, acc);
    gd = __ldg(a.ga4 + 8 * e + 2);
  } else {
    const bf16* src[NB];
#pragma unroll
    for (int nn = 0; nn < NB; nn++) {
      const int tg = 8 * nn + r;
      src[nn] = tg < n ? a.hf + size_t(p0 + tg) * kI : nullptr;
    }
    pair_chain<NB, F::kDnSC>(W, c0, c1, src, lane, acc);
    gd = __ldg(a.gs + 3 * e + 2);
  }
#pragma unroll
  for (int nn = 0; nn < NB; nn++)
#pragma unroll
    for (int c1 = 0; c1 < 2; c1++) {
      const int tg = 8 * nn + 2 * q + c1;
      size_t yr = size_t(p0 + tg);  // y row: the pair (base) or (row, combine slot) (P612)
      if (a.fast) {
        const int rw = __shfl_sync(~0u, rowL, tg & 31), ps = __shfl_sync(~0u, posL, tg & 31);
        yr = size_t(rw) * kTopK + ps;
      }
#pragma unroll
      for (int t = 0; t < 2; t++)
#pragma unroll
        for (int c2 = 0; c2 < 2; c2++) {
          const int c = c1 + 2 * c2;
          if (tg < n) a.y[yr * kH + 32 * j + 16 * t + r + 8 * c2] = __float2bfloat16_rn(__fmul_rn(acc[t][nn][c], gd));
        }
    }
  __threadfence();
  __syncwarp();
  int row = -1;
  bool done = false;
  if (lane < n) {
    row = a.fast ? rowL : __ldcg(&a.P->prow[p0 + lane]);
    done = atomicAdd(&a.S->ccnt[row * kCB + j], 1u) == kTopK - 1;
  }
  unsigned bal = __ballot_sync(~0u, done);
  if (!bal) return;
  __threadfence();
  while (bal) {  // the row's 8 pairs in combine-slot (expert id) order: s = fma(w_k, y_k, s)
    const int l = __ffs(bal) - 1;
    bal &= bal - 1;
    const int rw = __shfl_sync(~0u, row, l), col = 32 * j + lane;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; k++) {
      const int pr = a.fast ? rw * kTopK + k : __ldcg(&a.P->rpair[rw * kTopK + k]);
      const float wk = __ldcg(&a.P->cw[rw * kTopK + k]);
      s = __fmaf_rn(wk, bf(__ldcg(a.y + size_t(pr) * kH + col)), s);
    }
    bf16 o = __float2bfloat16_rn(s);
    if (a.shared) o = __float2bfloat16_rn(bf(o) + bf(a.shared[size_t(rw) * a.ldo + col]));
    a.out[size_t(rw) * a.ldo + col] = o;
    if (lane == 0) a.S->ccnt[rw * kCB + j] = 0;
  }
}

// ---- kDec: the persistent launch -------------------------------------------------------------------------------------
template <bool A4, bool CS>
__global__ void __launch_bounds__(kThreads, 2) k_dec(DecArgs a) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, nw = gridDim.x * (kThreads / 32);
  const int M = a.M, NRG = (M + kRG - 1) / kRG, NR = kRT * kRP * NRG, NT = a.fast ? M : (M + 3) / 4, B2 = NR + NT;
  // first items spread over the CTAs (SMs): warp w of CTA b takes item w · grid + b; then the queue
  int item = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, ngrp = -1, total = 0x7fffffff;
  bool first = true;
  if (item == 0 && lane == 0) a.S->ts[0] = gtime();
  for (;;) {
    if (item < NR) {
      const int tp = item / NRG, rg = item % NRG, t = tp / kRP, p = tp % kRP;
      const int nb = (min(kRG, M - kRG * rg) + 7) >> 3;
      switch (nb) {
        case 1: dec_router<1, A4>(a, t, p, rg, lane, first); break;
        case 2: dec_router<2, A4>(a, t, p, rg, lane, first); break;
        case 3: dec_router<3, A4>(a, t, p, rg, lane, first); break;
        default: dec_router<4, A4>(a, t, p, rg, lane, first); break;
      }
    } else {
      if (first) pdl_wait();
      if (item < B2) {
        dec_tail(a, item - NR, lane, NT);
      } else {
        if (ngrp < 0) {
          wait_ge(a.fast ? &a.S->ready2 : &a.S->plan_ready, 1u, lane);
          __threadfence();
          ngrp = __ldcg(&a.P->ngrp);
          total = B2 + ngrp * (F::kUpPairs + F::kDnPairs);
        }
        if (item >= total) break;
        const int x = item - B2;
        if (x < ngrp * F::kUpPairs) {
          const int G = x / F::kUpPairs, n = __ldcg(&a.P->grp[G].z);
          if (n > 8) dec_up<2, A4, CS>(a, G, x % F::kUpPairs, lane);
          else dec_up<1, A4, CS>(a, G, x % F::kUpPairs, lane);
        } else {
          const int y = x - ngrp * F::kUpPairs, G = y / F::kDnPairs, n = __ldcg(&a.P->grp[G].z);
          if (n > 8) dec_down<2, A4, CS>(a, G, y % F::kDnPairs, lane);
          else dec_down<1, A4, CS>(a, G, y % F::kDnPairs, lane);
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
    a.S->ready2 = 0;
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

// one CTA, thread e = expert e: rows of e in earlier blocks, pairs of e, first pair; tiles of TP pairs (expert order)
template <int TP>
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
  const int nt = (cnt + TP - 1) / TP, used = cnt > 0;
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
    for (int j = 0; j < nt; j++) tiles[pt + j] = make_int4(e, pc + TP * j, min(TP, cnt - TP * j), 0);
  }
  if (e == 319) {
    int tt = 0, uu = 0;
    for (int i = 0; i < 10; i++) { tt += ws[i][1]; uu += ws[i][2]; }
    meta[0] = tt;
    meta[1] = uu;
  }
}

__global__ void k_pf_place(const int* __restrict__ ids, const unsigned long long* __restrict__ bmsk,
                           const int* __restrict__ bbase, const int* __restrict__ eoff, const float* __restrict__ w,
                           int M, int* prow, int* rpair, int* pslot, float* cw) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * kTopK) return;
  const int row = i / kTopK, e = ids[i], b = row >> 6;
  const int pair = eoff[e] + bbase[b * kE + e] + __popcll(bmsk[size_t(b) * kE + e] & ((1ull << (row & 63)) - 1ull));
  int pos = 0;  // combine slot: the expert's rank by id among the row's 8
#pragma unroll
  for (int j = 0; j < kTopK; j++) pos += ids[row * kTopK + j] < e;
  prow[pair] = row;
  rpair[row * kTopK + pos] = pair;
  pslot[pair] = pos;
  cw[row * kTopK + pos] = w[i];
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

// P613: router CTA = 64 rows (18 warps: 9 pairs of expert tiles × 2 row halves; the router fragments read by two warps,
// the second from L1 — half the L2 → SM router traffic of k_pf_router) with the x → NVFP4 quantization of the stage's
// rows fused in (W4A4: xq != nullptr; one thread a 16-k block, k_pf_xquant's arithmetic) — the same chains, fold and
// quantization: same bits
constexpr int kPr2Rows = 64;
__global__ void __launch_bounds__(576) k_pf_router2(const uint4* __restrict__ rt, const bf16* __restrict__ x, int ldx,
                                                    int M, float* logits, float gs, float rgs, uint8_t* xq, uint8_t* xs) {
  extern __shared__ __align__(128) uint8_t sxd[];
  uint8_t(*sx)[kPr2Rows * kPrXS] = reinterpret_cast<uint8_t(*)[kPr2Rows * kPrXS]>(sxd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  const int tp = warp % 9, rh = warp / 9;
  const int r0 = kPr2Rows * blockIdx.x, nrow = min(kPr2Rows, M - r0);
  auto load = [&](int c) {  // rows × 128 k of part c: 64 × 16 pieces of 16 B
    for (int i = tid; i < kPr2Rows * 16; i += 576) {
      const int rr = i >> 4, pc = i & 15;
      const bool ok = rr < nrow;
      cp16(&sx[c & 1][rr * kPrXS + pc * 16], x + size_t(r0 + (ok ? rr : 0)) * ldx + 128 * c + 8 * pc, ok);
    }
  };
  const uint4* A0 = rt + size_t(2 * tp) * (kH / 16) * 32 + lane;
  const uint4* A1 = A0 + size_t(kH / 16) * 32;
  float tot[2][4][4] = {};
  load(0);
  cp_commit();
  const int lr = 8 * (lane >> 4) + (lane & 7), lk = 8 * ((lane >> 3) & 1);
#pragma unroll 1
  for (int c = 0; c < kRP; c++) {
    if (c + 1 < kRP) load(c + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (xq && tid < kPr2Rows * 8) {  // x → NVFP4: row tid / 8, the part's 16-k block tid % 8
      const int rr = tid >> 3, b = tid & 7;
      if (rr < nrow) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(&sx[c & 1][rr * kPrXS + 32 * b]);
        const uint4 u1 = *reinterpret_cast<const uint4*>(&sx[c & 1][rr * kPrXS + 32 * b + 16]);
        const uint32_t wv[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float v[16], am = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          v[2 * j] = bf16_lo(wv[j]);
          v[2 * j + 1] = bf16_hi(wv[j]);
          am = fmaxf(am, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
        }
        float os;
        const uint32_t sb = F4::block_scale(am, gs, rgs, os);
        uint32_t q0 = 0, q1 = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          q0 |= F4::e2m1x2(v[2 * j], v[2 * j + 1], os) << (8 * j);
          q1 |= F4::e2m1x2(v[8 + 2 * j], v[9 + 2 * j], os) << (8 * j);
        }
        const int kb = 8 * c + b;
        *reinterpret_cast<uint2*>(xq + size_t(r0 + rr) * (kH / 2) + 8 * kb) = make_uint2(q0, q1);
        xs[size_t(r0 + rr) * (kH / 16) + kb] = uint8_t(sb);
      }
    }
    float acc[2][4][4] = {};
    const uint32_t sb = smem_u32(&sx[c & 1][0]);
#pragma unroll
    for (int j = 0; j < kRKS; j++) {
      const int ks = c * kRKS + j;
      const uint4 a0 = __ldg(A0 + ks * 32), a1 = __ldg(A1 + ks * 32);
#pragma unroll
      for (int np = 0; np < 2; np++) {
        uint32_t b[4];
        ldsm4(b, sb + uint32_t((32 * rh + 16 * np + lr) * kPrXS + (16 * j + lk) * 2));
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
        const int row = 32 * rh + 8 * n + 2 * q + (i & 1), e = 16 * (2 * tp + t) + r + 8 * (i >> 1);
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
        for (int z = 0; z < 8; z++) s[z] = __fmaf_rn(wk, bf(vb[z]), s[z]);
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


// ==== kPrefill, fmt_nvfp4_a4 ==========================================================================================
// x rows → NVFP4 (thread = one 16-k block): codes [M][2048 B], scales [M][256]
__global__ void k_pf_xquant(const bf16* __restrict__ x, int ldx, int M, float gs, float rgs, uint8_t* xq, uint8_t* xs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * (kH / 16)) return;
  const int row = i / (kH / 16), b = i % (kH / 16);
  const uint4* src = reinterpret_cast<const uint4*>(x + size_t(row) * ldx + 16 * b);
  const uint4 u0 = src[0], u1 = src[1];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  float v[16], am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    v[2 * j] = bf16_lo(w[j]);
    v[2 * j + 1] = bf16_hi(w[j]);
    am = fmaxf(am, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
  }
  float os;
  const uint32_t sb = F4::block_scale(am, gs, rgs, os);
  uint32_t q0 = 0, q1 = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    q0 |= F4::e2m1x2(v[2 * j], v[2 * j + 1], os) << (8 * j);
    q1 |= F4::e2m1x2(v[8 + 2 * j], v[9 + 2 * j], os) << (8 * j);
  }
  *reinterpret_cast<uint2*>(xq + size_t(row) * (kH / 2) + 8 * b) = make_uint2(q0, q1);
  xs[size_t(row) * (kH / 16) + b] = uint8_t(sb);
}

// GEMM tiles: CTA = NP pairs (32·NP weight rows) × ≤ TP rows of one expert's tile, warps of 2 pairs × 32 rows, an ST-stage
// cp.async ring of one k64 step (weights NP KB + their scales NP/8 KB + TP rows × 32 B (+16 pad, ldmatrix
// conflict-free) + the rows' scales TP × 4 B). Every output is one m16n8k64 block-scaled chain over K in k order (the kDec
// chain), whatever the tile. gate/up: g, u, h = SwiGLU, then h → NVFP4 per 16 inter in the epilogue (hq / hs rows of the
// pairs). down: y = bf16(acc · αd) and the combine as ordered chains (below).
//   base   NP 8, TP 64,  256 threads, 3 stages, 2 CTAs an SM (gate/up and down)
//   P610   gate/up NP 8, TP 128, 512 threads, 4 stages, 1 CTA an SM; down NP 4, TP 128, 256 threads, 4 stages, 2 CTAs
//          an SM — weights reused over 128 rows (half the L2 → SM weight traffic), fewer prologues
constexpr int kA4XS = 48;
template <int NP, int TP, int NT, int ST, int CSA = 0>
struct A4Cfg {  // CSA: a P611 nibble / slot area a stage (80 B a pair), decoded one stage ahead into kOSA
  static constexpr int kOW = 0, kOSA = NP * 1024, kOXB = kOSA + NP * 128, kOSB = kOXB + TP * kA4XS;
  static constexpr int kOCS = kOSB + TP * 4, kStage = kOCS + CSA * NP * 80, kSmem = ST * kStage, kWarps = NT / 32;
  static_assert((NP / 2) * (TP / 32) == kWarps, "warps = pair groups × row groups");
  static_assert(NP * 64 % NT == 0 && 2 * TP <= NT && NP * 8 <= NT, "copy jobs");
};
using A4Base = A4Cfg<8, 64, 256, 3>;      // 12,544 B a stage, 37,632 B
using A4Up128 = A4Cfg<8, 128, 512, 4>;    // 15,872 B a stage, 63,488 B
using A4Dn128 = A4Cfg<4, 128, 256, 4>;    // 11,264 B a stage, 45,056 B
using A4Up128C = A4Cfg<8, 128, 512, 5, 1>;  // P610 + P611 gate/up: 16,512 B a stage, 82,560 B
constexpr int kA4Smem = A4Base::kSmem;
constexpr int kYS = 68;                        // staged y row stride (floats) of the chain epilogue
static_assert(8 * 16 * kYS * 4 <= A4Base::kSmem && 8 * 16 * kYS * 4 <= A4Dn128::kSmem, "chain staging fits the ring");

__device__ __forceinline__ void cp4p(void* s, const void* g, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_u32(s)), "l"(g), "r"(pred ? 4 : 0) : "memory");
}
// ordered-chain primitives (ERNIE P065 / P086)
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t atom_or(uint32_t* p, uint32_t v) {
  uint32_t o;
  asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
__device__ __forceinline__ uint32_t atom_cas(uint32_t* p, uint32_t c, uint32_t v) {
  uint32_t o;
  asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(o) : "l"(p), "r"(c), "r"(v) : "memory");
  return o;
}
__device__ __forceinline__ void st_rlx(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ float4 ldcg4p(const float* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void stcg4p(float* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ float4 fma4(float w, float4 y, float4 a) {
  return make_float4(__fmaf_rn(w, y.x, a.x), __fmaf_rn(w, y.y, a.y), __fmaf_rn(w, y.z, a.z), __fmaf_rn(w, y.w, a.w));
}
__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
  const uint32_t lo = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.x))) |
                      uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.y))) << 16;
  const uint32_t hi = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.z))) |
                      uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.w))) << 16;
  return make_uint2(lo, hi);
}
__device__ __forceinline__ float4 unpack_bf16x4(uint2 u) {
  return make_float4(bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y));
}

struct PfA4Args {
  const uint8_t* ex;
  const float* ga4;
  const uint8_t *bq, *bs;  // UP: x rows (gathered by prow), DOWN: h rows (the pairs')
  const int4* tiles;
  const int* meta;
  const int *prow, *rpair, *pslot;
  const float* wts;
  uint8_t *hq, *hs;        // UP: out
  float* run;              // DOWN: running sums [rows][4096]
  bf16* park;              // DOWN: parked y [pairs][4096]
  uint32_t* cst;           // DOWN: chain states [rows][16][4]: next slot (bits 0-3) ‖ parked slots (bits 8-15)
  bf16* out;
  const bf16* shared;
  int ldo, bpp;            // DOWN: 256-column blocks a pass
  const uint8_t* pool;     // P611: the escape pool (expert blocks in the cs layout)
  int hg = 0;              // P614: h (hq / hs) in 128-pair groups by k step: codes [p / 128][16][128][32 B], scales
                           // [p / 128][16][128][4 B] (the same bytes as rows of 512 + 64 B)
};

// P614 h layout: codes byte b (of 512) / scale block k (of 64) of pair p
__device__ __forceinline__ size_t hg_code(size_t p, int b) {
  return (p >> 7) * 65536 + size_t(b >> 5) * 4096 + (p & 127) * 32 + (b & 31);
}
__device__ __forceinline__ size_t hg_scale(size_t p, int k) {
  return (p >> 7) * 8192 + size_t(k >> 2) * 512 + (p & 127) * 4 + (k & 3);
}

template <bool UP, int NP, int TP, int NT, int ST, int MINB, bool CS>
__global__ void __launch_bounds__(NT, MINB) k_pf_a4(PfA4Args a) {
  namespace CZ = F4::cs;
  // P611 + P610 gate/up: the compressed scales decoded once a stage, one stage ahead, by 16·NP threads into the expanded
  // stage layout (off the MMA warps' dependency chains); otherwise each warp decodes its own words at use
  constexpr bool DA = CS && UP && TP == 128;
  using C = A4Cfg<NP, TP, NT, ST, DA ? 1 : 0>;
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int CPB = 256 / (32 * NP);  // CTA column blocks a 256-column block (DOWN)
  int ti, bx;
  if constexpr (UP) {
    ti = blockIdx.y;
    bx = blockIdx.x;
    if (ti >= __ldg(a.meta)) return;
  } else {  // passes of bpp 256-column blocks, inside a pass the tiles in expert order, the pass's blocks of a tile adjacent
    const int ntl = __ldg(a.meta), t = blockIdx.x, cpp = a.bpp * CPB;
    if (t >= ntl * kPfCB * CPB) return;
    const int per = ntl * cpp, pass = t / per, rr = t - pass * per;
    ti = rr / cpp;
    bx = pass * cpp + rr % cpp;
  }
  const int4 tl = __ldg(a.tiles + ti);
  const int e = tl.x, p0 = tl.y, n = tl.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  constexpr int PB = UP ? F::kUpPairB : F::kDnPairB, NC = UP ? kH / 64 : kI / 64;
  constexpr int RB = UP ? kH / 2 : kI / 2, RS = UP ? kH / 16 : kI / 16;  // B row bytes / scale bytes
  const uint8_t* W = a.ex + size_t(e) * kExpertBytes + (UP ? 0 : kUpBytes) + size_t(NP * bx) * PB;
  constexpr int NSC = UP ? F::kUpSC : F::kDnSC;
  const uint8_t* EB = a.ex + size_t(e) * CZ::kExpert;  // P611 cs regions of the expert
  const size_t pg0 = size_t(NP) * bx;                  // the CTA's first pair
  // copy jobs a stage: NP·64 / NT weight pieces, (tid < 8·NP) one 16-B weight-scale piece, (tid < 2·TP) a B row half,
  // then TP B rows' 4 scale bytes (threads 2·TP … or, when 2·TP = NT, threads 0 … TP − 1 again)
  const int jt = tid >> 1, bh = tid & 1;
  const bool jok = tid < 2 * TP && jt < n;
  const size_t jrow = UP ? size_t(jok ? __ldg(a.prow + p0 + jt) : 0) : size_t(p0 + (jok ? jt : 0));
  const bool hg = !UP && a.hg;  // P614: the down's h rows by k step (contiguous stage loads)
  const uint8_t* bsrc = hg ? a.bq + hg_code(jrow, 16 * bh) : a.bq + jrow * RB + 16 * bh;
  const int bstp = hg ? 4096 : 32;
  constexpr bool kSWrap = 2 * TP + TP > NT;  // scale jobs on threads 0 … TP − 1
  const int st_ = kSWrap ? tid : tid - 2 * TP;
  const bool sok = st_ >= 0 && st_ < TP && st_ < n;
  const size_t srow = UP ? size_t(sok ? __ldg(a.prow + p0 + st_) : 0) : size_t(p0 + (sok ? st_ : 0));
  const uint8_t* ssrc = hg ? a.bs + hg_scale(srow, 0) : a.bs + srow * RS;
  const int sstp = hg ? 512 : 4;
  const bool sjob = st_ >= 0 && st_ < TP;
  auto load = [&](int c) {
    uint8_t* st = sm + (c % ST) * C::kStage;
    const int sc = c >> 1, kk = c & 1;
#pragma unroll
    for (int h = 0; h < NP * 64 / NT; h++) {
      const int pc = tid + NT * h, pp = pc >> 6, T = (pc >> 5) & 1, lc = pc & 31;
      if constexpr (CS)
        cp16(st + C::kOW + pc * 16, EB + (UP ? CZ::kUC : CZ::kDC) + ((pg0 + pp) * NSC + sc) * 2048 + (2 * kk + T) * 512 +
                                        lc * 16);
      else
        cp16(st + C::kOW + pc * 16, W + size_t(pp) * PB + size_t(sc) * F::kSuperB + (2 * kk + T) * 512 + lc * 16);
    }
    if constexpr (CS) {  // the k64 step's 16 nibble words (64 B) and the super-chunk's slots (16 B) a pair
      if (tid < 5 * NP) {
        const int pp = tid / 5, pc = tid % 5;
        const size_t x = (pg0 + pp) * NSC + sc;
        cp16(st + (DA ? C::kOCS + pp * 80 : C::kOSA + pp * 128) + pc * 16,
             pc < 4 ? EB + (UP ? CZ::kUN : CZ::kDN) + x * 128 + kk * 64 + pc * 16 : EB + (UP ? CZ::kUS : CZ::kDS) + x * 16);
      }
    } else if (tid < 8 * NP) {
      const int pp = tid >> 3, gg = tid & 7;
      cp16(st + C::kOSA + pp * 128 + gg * 16, W + size_t(pp) * PB + size_t(sc) * F::kSuperB + 2048 + 32 * gg + 16 * kk);
    }
    if (tid < 2 * TP) cp16(st + C::kOXB + jt * kA4XS + 16 * bh, bsrc + bstp * c, jok);
    if (sjob) cp4p(st + C::kOSB + st_ * 4, ssrc + sstp * c, sok);
  };
  constexpr int NRG = TP / 32;
  const int pr = warp / NRG, th = warp % NRG;
  const bool act = 32 * th < n;  // warp-uniform: rows of this warp exist (else its MMAs are skipped — zeros anyway)
  uint32_t hb[2][2], hbm[2], hb0[2];  // P611: this lane's row bases of its pairs' tiles, escape bitmaps, first blocks
  if constexpr (CS && !DA)
#pragma unroll
    for (int pp = 0; pp < 2; pp++) {
      const uint8_t* hd = EB + (UP ? CZ::kUH : CZ::kDH) + (pg0 + 2 * pr + pp) * 48;
      hb[pp][0] = __ldg(hd + (2 * g) * 2 + (lane & 1));
      hb[pp][1] = __ldg(hd + (2 * g + 1) * 2 + (lane & 1));
      hbm[pp] = __ldg(reinterpret_cast<const uint32_t*>(hd + 32));
      hb0[pp] = __ldg(reinterpret_cast<const uint32_t*>(hd + 36));
    }
  // DA: thread tid < 16·NP decodes pair dpp's nibble word dwl = 2g + T (both row halves) each stage
  const int dpp = tid >> 4, dwl = tid & 15;
  uint32_t db = 0, dbm = 0, db0 = 0;
  if constexpr (DA)
    if (tid < 16 * NP) {
      const uint8_t* hd = EB + CZ::kUH + (pg0 + dpp) * 48;
      db = __ldg(reinterpret_cast<const uint16_t*>(hd) + dwl);
      dbm = __ldg(reinterpret_cast<const uint32_t*>(hd + 32));
      db0 = __ldg(reinterpret_cast<const uint32_t*>(hd + 36));
    }
  auto decode = [&](int c) {
    if (tid >= 16 * NP) return;
    uint8_t* st = sm + (c % ST) * C::kStage;
    const int sc = c >> 1, kk = c & 1, g8 = dwl >> 1, T = dwl & 1;
    uint2 v;
    if ((dbm >> sc) & 1u) {  // escaped super-chunk: its expanded words from the pool (rare, dependent)
      const uint32_t b = db0 + __popc(dbm & ((1u << sc) - 1u));
      v = __ldg(reinterpret_cast<const uint2*>(a.pool + size_t(b) * 256 + (4 * g8 + 2 * kk + T) * 8));
    } else {
      const uint32_t nw = *reinterpret_cast<const uint32_t*>(st + C::kOCS + dpp * 80 + dwl * 4);
      const uint4 sl = *reinterpret_cast<const uint4*>(st + C::kOCS + dpp * 80 + 64);
      v.x = CZ::patch(CZ::expand(nw, 0, db & 255u), sl, 16 * kk + dwl, 0);
      v.y = CZ::patch(CZ::expand(nw, 1, db >> 8), sl, 16 * kk + dwl, 1);
    }
    *reinterpret_cast<uint2*>(st + C::kOSA + dpp * 128 + g8 * 16 + 2 * T * 4) = v;
  };
  float acc[2][2][4][4];  // [pair][tile][n8][c]
#pragma unroll
  for (int pp = 0; pp < 2; pp++)
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int nn = 0; nn < 4; nn++) acc[pp][t][nn][0] = acc[pp][t][nn][1] = acc[pp][t][nn][2] = acc[pp][t][nn][3] = 0.f;
#pragma unroll
  for (int c = 0; c < ST - 1; c++) {
    load(c);
    cp_commit();
  }
  if constexpr (DA) {  // stage 0 landed and decoded before the loop (its first barrier publishes it)
    cp_wait<ST - 2>();
    __syncthreads();
    decode(0);
  }
  const int lr = 8 * (lane >> 4) + (lane & 7), lk = 16 * ((lane >> 3) & 1);
#pragma unroll 1
  for (int c = 0; c < NC; c++) {
    if constexpr (DA) cp_wait<ST - 3>();  // stages c and c + 1 landed
    else cp_wait<ST - 2>();
    __syncthreads();
    if (c + ST - 1 < NC) load(c + ST - 1);
    cp_commit();
    if constexpr (DA)
      if (c + 1 < NC) decode(c + 1);
    if (!act) continue;
    const uint8_t* st = sm + (c % ST) * C::kStage;
    uint4 A[2][2];
    uint32_t sa[2][2], sb[4], b[2][4];
#pragma unroll
    for (int pp = 0; pp < 2; pp++)
#pragma unroll
      for (int T = 0; T < 2; T++) {
        const int P = 2 * pr + pp;
        A[pp][T] = *reinterpret_cast<const uint4*>(st + C::kOW + ((2 * P + T) * 32 + lane) * 16);
        if constexpr (CS && !DA) {
          const int sc = c >> 1, kk = c & 1;
          if ((hbm[pp] >> sc) & 1u) {  // escaped super-chunk: the expanded word from the pool (rare, dependent)
            const uint32_t b = hb0[pp] + __popc(hbm[pp] & ((1u << sc) - 1u));
            sa[pp][T] = __ldg(reinterpret_cast<const uint32_t*>(a.pool + size_t(b) * 256 + (4 * g + 2 * kk + T) * 8 +
                                                                4 * (lane & 1)));
          } else {
            const uint32_t nw = *reinterpret_cast<const uint32_t*>(st + C::kOSA + P * 128 + (2 * g + T) * 4);
            const uint4 sl = *reinterpret_cast<const uint4*>(st + C::kOSA + P * 128 + 64);
            sa[pp][T] = CZ::patch(CZ::expand(nw, lane & 1, hb[pp][T]), sl, 16 * kk + 2 * g + T, lane & 1);
          }
        } else {
          sa[pp][T] = *reinterpret_cast<const uint32_t*>(st + C::kOSA + P * 128 + g * 16 + (2 * T + (lane & 1)) * 4);
        }
      }
#pragma unroll
    for (int np = 0; np < 2; np++) ldsm4(b[np], smem_u32(st + C::kOXB) + uint32_t((32 * th + 16 * np + lr) * kA4XS + lk));
#pragma unroll
    for (int nn = 0; nn < 4; nn++) sb[nn] = *reinterpret_cast<const uint32_t*>(st + C::kOSB + (32 * th + 8 * nn + g) * 4);
#pragma unroll
    for (int pp = 0; pp < 2; pp++)
#pragma unroll
      for (int T = 0; T < 2; T++)
#pragma unroll
        for (int nn = 0; nn < 4; nn++)
          F4::mma(acc[pp][T][nn], A[pp][T], b[nn >> 1][2 * (nn & 1)], b[nn >> 1][2 * (nn & 1) + 1], sa[pp][T], sb[nn]);
  }
  cp_wait<0>();
  __syncthreads();
  if constexpr (UP) {  // h → NVFP4 tile [TP rows][NP·8 B] + scales [TP][NP] staged, then 16-B / 8-B stores
    uint8_t* hq_t = sm;
    uint8_t* hs_t = sm + TP * NP * 8;
    const float ag = __ldg(a.ga4 + 8 * e), au = __ldg(a.ga4 + 8 * e + 1);
    const float gs2 = __ldg(a.ga4 + 8 * e + 3), rgs2 = __ldg(a.ga4 + 8 * e + 4);
    if (act)
#pragma unroll
    for (int pp = 0; pp < 2; pp++)
#pragma unroll
      for (int nn = 0; nn < 4; nn++)
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          const int tok = 32 * th + 8 * nn + 2 * q + cc, P = 2 * pr + pp;
          const float v0 = bf(swiglu(bf16r(__fmul_rn(acc[pp][0][nn][cc], ag)), bf16r(__fmul_rn(acc[pp][1][nn][cc], au))));
          const float v1 =
              bf(swiglu(bf16r(__fmul_rn(acc[pp][0][nn][cc + 2], ag)), bf16r(__fmul_rn(acc[pp][1][nn][cc + 2], au))));
          quant_h16(v0, v1, gs2, rgs2, lane, true, hq_t + tok * (NP * 8), hs_t + tok * NP, P);
        }
    __syncthreads();
    for (int i = tid; i < TP * (NP / 2); i += NT) {
      const int tok = i / (NP / 2), pc = i % (NP / 2);
      if (tok < n) {
        const size_t p = size_t(p0 + tok);
        const int b = NP * 8 * bx + 16 * pc;
        *reinterpret_cast<uint4*>(a.hq + (a.hg ? hg_code(p, b) : p * (kI / 2) + b)) =
            *reinterpret_cast<const uint4*>(hq_t + tok * (NP * 8) + 16 * pc);
      }
    }
    for (int tok = tid; tok < n; tok += NT) {
      if (a.hg) {  // P614: NP / 4 words of 4 scales, one a k step
#pragma unroll
        for (int w4 = 0; w4 < NP / 4; w4++)
          *reinterpret_cast<uint32_t*>(a.hs + hg_scale(size_t(p0 + tok), NP * bx + 4 * w4)) =
              *reinterpret_cast<const uint32_t*>(hs_t + tok * NP + 4 * w4);
      } else if constexpr (NP == 8)
        *reinterpret_cast<uint2*>(a.hs + size_t(p0 + tok) * (kI / 16) + 8 * bx) = *reinterpret_cast<const uint2*>(hs_t + tok * 8);
      else
        *reinterpret_cast<uint32_t*>(a.hs + size_t(p0 + tok) * (kI / 16) + 4 * bx) = *reinterpret_cast<const uint32_t*>(hs_t + tok * 4);
    }
  } else {
    // combine as ordered chains (ERNIE P065 / P086): per (row, 64-column quarter of the 256-column block) a chain
    // run[row] = Σ_slot fma(w, y, ·) in slot order; a pair's y is applied by the lane that finds the chain at its slot,
    // otherwise parked (bf16, exact) and applied by whichever owner reaches that slot — lock-free, nobody waits; the
    // 8th application writes out (+ shared). Lane j < 16 owns pair j's chain state, the data lanes move 16 pairs × 64
    // columns coalesced (lanes 0–15 one pair, 16–31 the next), the sums kept in place of y in shared memory.
    const float ad = __ldg(a.ga4 + 8 * e + 2);
    float* ysw = reinterpret_cast<float*>(sm) + warp * 16 * kYS;
    const int col = 32 * NP * bx + 64 * pr, half = lane >> 4, c4 = lane & 15;
    const uint64_t pl = pol_last();
#pragma unroll 1
    for (int hh = 0; hh < 2; hh++) {
      if (32 * th + 16 * hh >= n) break;  // warp-uniform
      __syncwarp();
#pragma unroll
      for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
        for (int pp = 0; pp < 2; pp++)
#pragma unroll
          for (int T = 0; T < 2; T++)
#pragma unroll
            for (int c = 0; c < 4; c++)  // (static acc indices)
              ysw[(8 * n2 + 2 * q + (c & 1)) * kYS + 32 * pp + 16 * T + g + 8 * (c >> 1)] =
                  bf16r(__fmul_rn(hh ? acc[pp][T][2 + n2][c] : acc[pp][T][n2][c], ad));
      __syncwarp();
      const int qj = 32 * th + 16 * hh + lane;
      const bool valid = lane < 16 && qj < n;
      int pj = 0, rowj = 0, kj = 0;
      float wj = 0.f;
      uint32_t* spj = a.cst;
      uint32_t sj = 0;
      if (valid) {
        pj = p0 + qj;
        rowj = __ldg(a.prow + pj);
        kj = __ldg(a.pslot + pj);
        wj = __ldg(a.wts + rowj * kTopK + kj);
        spj = a.cst + size_t(rowj) * (kPfCB * 4) + (col >> 6);
        sj = ld_acq(spj);
      }
      bool own = valid && (sj & 15u) == uint32_t(kj);
      float4* y4 = reinterpret_cast<float4*>(ysw) + c4;
      const unsigned pm = __ballot_sync(~0u, valid && !own);
      if (pm) {  // park, then tell the chain; if it reached the slot meanwhile, the pair is ours after all
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int jj = 2 * i + half, pii = __shfl_sync(~0u, pj, jj);
          if (pm >> jj & 1u)
            *reinterpret_cast<uint2*>(a.park + size_t(pii) * kH + col + 4 * c4) = pack_bf16x4(y4[jj * (kYS / 4)]);
        }
        __threadfence();
        __syncwarp();
        if (valid && !own) {
          const uint32_t o = atom_or(spj, 1u << (8 + kj));
          own = (o & 15u) == uint32_t(kj);
          sj = o | (1u << (8 + kj));
        }
      }
      const unsigned om = __ballot_sync(~0u, own);
      if (!om) continue;
      __syncwarp();  // the state acquires before the running-sum loads
#pragma unroll
      for (int i0 = 0; i0 < 8; i0 += 4) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int jj = 2 * (i0 + u) + half;
          const int rii = __shfl_sync(~0u, rowj, jj), kii = __shfl_sync(~0u, kj, jj);
          v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
          if ((om >> jj & 1u) && kii != 0) v[u] = ldcg4p(a.run + size_t(rii) * kH + col + 4 * c4, pl);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int jj = 2 * (i0 + u) + half;
          const float wii = __shfl_sync(~0u, wj, jj);
          float4& y = y4[jj * (kYS / 4)];
          if (om >> jj & 1u) y = fma4(wii, y, v[u]);
        }
      }
      int nx = kj + 1;
      for (;;) {
        for (;;) {  // parked successors, in slot order
          const bool need = own && nx < kTopK && (sj >> (8 + nx) & 1u);
          const unsigned nm = __ballot_sync(~0u, need);
          if (!nm) break;
          int sp = 0;
          float sw = 0.f;
          if (need) sp = __ldcg(a.rpair + rowj * kTopK + nx), sw = __ldg(a.wts + rowj * kTopK + nx);
#pragma unroll
          for (int i0 = 0; i0 < 8; i0 += 4) {
            float4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
              const int jj = 2 * (i0 + u) + half, spi = __shfl_sync(~0u, sp, jj);
              if (nm >> jj & 1u)
                v[u] = unpack_bf16x4(__ldcg(reinterpret_cast<const uint2*>(a.park + size_t(spi) * kH + col + 4 * c4)));
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
              const int jj = 2 * (i0 + u) + half;
              const float swi = __shfl_sync(~0u, sw, jj);
              float4& y = y4[jj * (kYS / 4)];
              if (nm >> jj & 1u) y = fma4(swi, v[u], y);
            }
          }
          if (need) nx++;
        }
        const bool fin = own && nx == kTopK;
        const unsigned fm = __ballot_sync(~0u, fin);
        if (fm) {  // complete sums: out = bf16(routed) (+ shared, bf16), and the chain reset for the next call
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int jj = 2 * i + half, rii = __shfl_sync(~0u, rowj, jj);
            if (fm >> jj & 1u) {
              const float4 y = y4[jj * (kYS / 4)];
              uint2 o = pack_bf16x4(y);
              if (a.shared) {
                const float4 r = unpack_bf16x4(o);
                const float4 sh = unpack_bf16x4(*reinterpret_cast<const uint2*>(a.shared + size_t(rii) * a.ldo + col + 4 * c4));
                o = pack_bf16x4(make_float4(r.x + sh.x, r.y + sh.y, r.z + sh.z, r.w + sh.w));
              }
              *reinterpret_cast<uint2*>(a.out + size_t(rii) * a.ldo + col + 4 * c4) = o;
            }
          }
          if (fin) {
            st_rlx(spj, 0u);
            own = false;
          }
        }
        const unsigned rm = __ballot_sync(~0u, own);
        if (!rm) break;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int jj = 2 * i + half, rii = __shfl_sync(~0u, rowj, jj);
          if (rm >> jj & 1u) stcg4p(a.run + size_t(rii) * kH + col + 4 * c4, y4[jj * (kYS / 4)], pl);
        }
        __threadfence();
        __syncwarp();  // the running sums stored before lane j lets go
        if (own) {
          const uint32_t o = atom_cas(spj, sj, (sj & ~15u) | uint32_t(nx));
          if (o == sj) own = false;
          else sj = o;  // a successor got parked meanwhile: apply it, try again
        }
        if (!__ballot_sync(~0u, own)) break;
        __syncwarp();  // the CAS results (acquire) before the parked loads
      }
    }
  }
}

// ---- pack kernels ----------------------------------------------------------------------------------------------------
__global__ void k_set_gs(float* gs, float g0, float g1, float g2, float lift) {
  gs[0] = g0 * lift;
  gs[1] = g1 * lift;
  gs[2] = g2 * lift;
}
// W4A4 per-expert factors from weight_scale_2 (gs, as stored) and the input scales: αg, αu, αd, gs2 = 1 / a2, 1 / gs2
__global__ void k_set_a4(float* ga4, const float* __restrict__ gs, float a1, const float* __restrict__ a2) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= kE) return;
  const float s2 = 1.0f / a2[e];
  ga4[8 * e] = __fmul_rn(gs[3 * e], a1);
  ga4[8 * e + 1] = __fmul_rn(gs[3 * e + 1], a1);
  ga4[8 * e + 2] = __fmul_rn(gs[3 * e + 2], a2[e]);
  ga4[8 * e + 3] = s2;
  ga4[8 * e + 4] = 1.0f / s2;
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

// prefill W4A4 tile kernels: base (64 rows) / P610 (128 rows), expanded / P611 compressed scales
template <bool CS>
void pf_attr() {
  CUDA_CHECK(cudaFuncSetAttribute(k_pf_a4<true, 8, 64, 256, 3, 2, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kA4Smem));
  CUDA_CHECK(cudaFuncSetAttribute(k_pf_a4<false, 8, 64, 256, 3, 2, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kA4Smem));
  CUDA_CHECK(cudaFuncSetAttribute(k_pf_a4<true, 8, 128, 512, CS ? 5 : 4, 1, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  CS ? A4Up128C::kSmem : A4Up128::kSmem));
  CUDA_CHECK(cudaFuncSetAttribute(k_pf_a4<false, 4, 128, 256, 4, 2, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  A4Dn128::kSmem));
}
template <bool CS>
void pf_up(bool t128, int tb, const PfA4Args& b, cudaStream_t s) {
  if (t128)
    k_pf_a4<true, 8, 128, 512, CS ? 5 : 4, 1, CS><<<dim3(kI / 128, tb), 512, CS ? A4Up128C::kSmem : A4Up128::kSmem, s>>>(b);
  else k_pf_a4<true, 8, 64, 256, 3, 2, CS><<<dim3(kI / 128, tb), kThreads, kA4Smem, s>>>(b);
}
template <bool CS>
void pf_dn(bool t128, int tb, const PfA4Args& b, cudaStream_t s) {
  if (t128) k_pf_a4<false, 4, 128, 256, 4, 2, CS><<<tb * kPfCB * 2, 256, A4Dn128::kSmem, s>>>(b);
  else k_pf_a4<false, 8, 64, 256, 3, 2, CS><<<tb * kPfCB, kThreads, kA4Smem, s>>>(b);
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
MoeW* moe_alloc(Fmt fmt) {
  auto* w = new MoeW;
  w->fmt = fmt;
  w->cs = fmt == kW4A4 && patch::on(patch::moe_scale4);
  if (w->cs) {
    CUDA_CHECK(cudaMalloc(&w->ex, size_t(kE) * F4::cs::kExpert));
    // escape pool: room for kPoolFrac of the super-chunks while packing, cut to what was taken at moe_set_input_scales
    w->cap = unsigned(size_t(kE) * (F::kUpPairs * F::kUpSC + F::kDnPairs * F::kDnSC) * kPoolFrac);
    CUDA_CHECK(cudaMalloc(&w->pool, size_t(w->cap) * 256));
    CUDA_CHECK(cudaMalloc(&w->pcnt, 2 * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(w->pcnt, 0, 2 * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&w->flag, F::kUpPairs * F::kUpSC + F::kDnPairs * F::kDnSC));
  } else {
    CUDA_CHECK(cudaMalloc(&w->ex, size_t(kE) * kExpertBytes));
  }
  CUDA_CHECK(cudaMalloc(&w->gs, size_t(kE) * 3 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&w->ga4, size_t(kE) * 8 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&w->rt, kRouterBytes));
  CUDA_CHECK(cudaMalloc(&w->bias, kE * sizeof(float)));
  return w;
}
void moe_free(MoeW* w) {
  if (!w) return;
  cudaFree(w->ex);
  cudaFree(w->gs);
  cudaFree(w->ga4);
  cudaFree(w->rt);
  cudaFree(w->bias);
  if (w->pool) cudaFree(w->pool);
  if (w->pcnt) cudaFree(w->pcnt);
  if (w->flag) cudaFree(w->flag);
  delete w;
}
void moe_pack_expert(MoeW* w, int e, const ExpertSrc& src, cudaStream_t s) {
  if (w->cs) {  // P611: codes, row bases, escape flags → pool blocks, nibbles + slots (+ escaped super-chunks)
    namespace C = F4::cs;
    F::PackSrc a{src, w->ex + size_t(e) * C::kExpert};
    constexpr int NR = F::kUpPairs * F::kUpSC + F::kDnPairs * F::kDnSC;
    C::k_pack_codes<<<cdiv((F::kUpPairs * F::kUpSC + F::kDnPairs * F::kDnSC) * 128, 256), 256, 0, s>>>(a);
    C::k_base<<<cdiv(2 * kI + kH, 8), 256, 0, s>>>(src, a.dst);
    C::k_rec<0><<<cdiv(NR, 8), 256, 0, s>>>(src, a.dst, w->flag, w->pool);
    C::k_alloc<<<cdiv(F::kUpPairs + F::kDnPairs, 64), 64, 0, s>>>(a.dst, w->flag, w->pcnt, w->cap);
    C::k_rec<1><<<cdiv(NR, 8), 256, 0, s>>>(src, a.dst, w->flag, w->pool);
    k_set_gs<<<1, 1, 0, s>>>(w->gs + 3 * e, src.g_gate, src.g_up, src.g_down, 1.0f);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  F::PackSrc a{src, w->ex + size_t(e) * kExpertBytes};
  if (w->fmt == kW4A4) {
    F4::k_pack<<<cdiv(F4::pack_threads(), 256), 256, 0, s>>>(a);
    k_set_gs<<<1, 1, 0, s>>>(w->gs + 3 * e, src.g_gate, src.g_up, src.g_down, 1.0f);
  } else {
    F::k_pack<<<cdiv(F::pack_threads(), 256), 256, 0, s>>>(a);
    k_set_gs<<<1, 1, 0, s>>>(w->gs + 3 * e, src.g_gate, src.g_up, src.g_down, F::kLift);
  }
  CUDA_CHECK(cudaGetLastError());
}
void moe_set_input_scales(MoeW* w, const float* gate_up_in, const float* down_in, cudaStream_t s) {
  if (w->fmt != kW4A4) return;
  // upstream (FlashInfer CUTLASS, the auto backend on SM12x): one activation scale per layer and input —
  // amax_for_moe_activation_quant = the max over all experts (and gate / up) of input_scale
  float a1 = 0.f, a2 = 0.f;
  for (int i = 0; i < 2 * kE; i++) a1 = std::max(a1, gate_up_in[i]);
  for (int e = 0; e < kE; e++) a2 = std::max(a2, down_in[e]);
  w->a1 = a1;
  w->gs1 = 1.0f / a1;
  w->rgs1 = 1.0f / w->gs1;
  float* d2 = nullptr;
  CUDA_CHECK(cudaMallocAsync(&d2, kE * sizeof(float), s));
  std::vector<float> h2(kE, a2);
  CUDA_CHECK(cudaMemcpyAsync(d2, h2.data(), kE * sizeof(float), cudaMemcpyHostToDevice, s));
  k_set_a4<<<cdiv(kE, 128), 128, 0, s>>>(w->ga4, w->gs, a1, d2);
  CUDA_CHECK(cudaFreeAsync(d2, s));
  CUDA_CHECK(cudaStreamSynchronize(s));  // h2 is a host temporary
  CUDA_CHECK(cudaGetLastError());
  if (w->cs) {  // P611: the escape pool cut to the blocks taken (headers hold indices: the copy keeps them)
    unsigned c[2];
    CUDA_CHECK(cudaMemcpy(c, w->pcnt, sizeof c, cudaMemcpyDeviceToHost));
    if (c[1]) qlog::fail("moe", "P611 escape pool full: %u pairs over %u blocks (raise kPoolFrac)", c[1], w->cap);
    uint8_t* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(size_t(c[0]) * 256, 256)));
    if (c[0]) CUDA_CHECK(cudaMemcpy(p, w->pool, size_t(c[0]) * 256, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(w->pool));
    CUDA_CHECK(cudaFree(w->flag));
    w->pool = p, w->flag = nullptr, w->cap = c[0];
  }
}
size_t moe_bytes(const MoeW* w, unsigned* escaped) {
  if (escaped) *escaped = w->cs ? w->cap : 0;
  return size_t(kE) * (w->cs ? F4::cs::kExpert : kExpertBytes) + (w->cs ? size_t(w->cap) * 256 : 0);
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
    pf_attr<false>();
    pf_attr<true>();
    CUDA_CHECK(cudaFuncSetAttribute(k_pf_router2, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * kPr2Rows * kPrXS));
  }
  int occ = 0, occ4 = 0;
  int occ5 = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_dec<false, false>, kThreads, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ4, k_dec<true, false>, kThreads, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ5, k_dec<true, true>, kThreads, 0));
  occ = std::min(occ, std::min(occ4, occ5));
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
  sc->dxq = dalloc<uint8_t>(size_t(kDecMax) * (kH / 2), s);
  sc->dxs = dalloc<uint8_t>(size_t(kDecMax) * (kH / 16), s);
  sc->dhq = dalloc<uint8_t>(size_t(kMaxPairsD) * (kI / 2), s);
  sc->dhs = dalloc<uint8_t>(size_t(kMaxPairsD) * (kI / 16), s);
  sc->pxq = dalloc<uint8_t>(size_t(P) * (kH / 2), s);
  sc->pxs = dalloc<uint8_t>(size_t(P) * (kH / 16), s);
  sc->phq = dalloc<uint8_t>(size_t(pairs) * (kI / 2), s);
  sc->phs = dalloc<uint8_t>(size_t(pairs) * (kI / 16), s);
  sc->pslot = dalloc<int>(pairs, s);
  sc->pcw = dalloc<float>(pairs, s);
  sc->run = dalloc<float>(size_t(P) * kH, s);
  sc->cst = dalloc<unsigned>(size_t(P) * kPfCB * 4, s, true);
  return sc;
}
void moe_scratch_free(MoeScratch* sc) {
  if (!sc) return;
  void* ps[] = {sc->P, sc->S, sc->rpart, sc->dlogits, sc->xf, sc->hf, sc->dy, sc->plogits, sc->pw, sc->pids,
                sc->bmsk, sc->bbase, sc->eoff, sc->tiles, sc->meta, sc->prow, sc->rpair, sc->ph, sc->py, sc->pcnt,
                sc->dxq, sc->dxs, sc->dhq, sc->dhs, sc->pxq, sc->pxs, sc->phq, sc->phs, sc->pslot, sc->run, sc->cst, sc->pcw};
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
              sc->rpart, sc->dlogits, sc->xf, sc->hf, sc->dy, sc->P, sc->S,
              sc->dxq, sc->dxs, sc->dhq, sc->dhs, w->ga4, w->gs1, w->rgs1,
              patch::on(patch::moe_dec_route) ? 1 : 0, w->pool};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(sc->nblk_dec);
    cfg.blockDim = dim3(kThreads);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (w->cs) CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dec<true, true>, a));
    else if (w->fmt == kW4A4) CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dec<true, false>, a));
    else CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dec<false, false>, a));
    return;
  }
  if (ldx % 8 || ldo % 8) qlog::fail("moe", "prefill needs 16-B aligned rows (ldx %d, ldo %d)", ldx, ldo);
  for (int r0 = 0; r0 < M; r0 += sc->max_pf) {
    const bool t128 = w->fmt == kW4A4 && patch::on(patch::moe_pf_t128);
    const int TP = t128 ? 128 : kTileP;
    const int m = std::min(sc->max_pf, M - r0), nb = (m + 63) / 64, tb = kE + m * kTopK / TP + 1;
    const bf16* xr = x + size_t(r0) * ldx;
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[0], s));
    CUDA_CHECK(cudaMemsetAsync(sc->bmsk, 0, size_t(nb) * kE * sizeof(unsigned long long), s));
    const bool r2 = patch::on(patch::moe_pf_router2);
    if (r2)
      k_pf_router2<<<cdiv(m, kPr2Rows), 576, 2 * kPr2Rows * kPrXS, s>>>(w->rt, xr, ldx, m, sc->plogits, w->gs1, w->rgs1,
                                                                      w->fmt == kW4A4 ? sc->pxq : nullptr, sc->pxs);
    else k_pf_router<<<cdiv(m, kPrRows), 288, 0, s>>>(w->rt, xr, ldx, m, sc->plogits);
    if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[4], s));
    k_pf_topk<<<cdiv(m, 8), 256, 0, s>>>(sc->plogits, w->bias, m, sc->pids, sc->pw, sc->bmsk,
                                         ids ? ids + size_t(r0) * kTopK : nullptr, wts ? wts + size_t(r0) * kTopK : nullptr);
    if (t128) k_pf_scan<128><<<1, 320, 0, s>>>(sc->bmsk, nb, sc->bbase, sc->eoff, sc->tiles, sc->meta);
    else k_pf_scan<kTileP><<<1, 320, 0, s>>>(sc->bmsk, nb, sc->bbase, sc->eoff, sc->tiles, sc->meta);
    k_pf_place<<<cdiv(m * kTopK, 256), 256, 0, s>>>(sc->pids, sc->bmsk, sc->bbase, sc->eoff, sc->pw, m, sc->prow,
                                                     sc->rpair, sc->pslot, sc->pcw);
    if (w->fmt == kW4A4) {
      if (!r2) k_pf_xquant<<<cdiv(m * (kH / 16), 256), 256, 0, s>>>(xr, ldx, m, w->gs1, w->rgs1, sc->pxq, sc->pxs);
      // down passes: bpp 256-column blocks a pass (a power of two dividing 16), a pass's running sums ≤ 8 MB — more
      // passes re-read h, fewer push the sums out of L2 (4096 rows, measured: 1 / 2 / 4 blocks 5.82 / 5.63 / 5.95 ms)
      int bpp = 1;
      while (bpp < kPfCB && size_t(m) * 256 * 4 * (2 * bpp) <= (size_t(8) << 20)) bpp *= 2;
      PfA4Args b{w->ex, w->ga4, sc->pxq, sc->pxs, sc->tiles, sc->meta, sc->prow, sc->rpair, sc->pslot, sc->pcw,
                 sc->phq, sc->phs, sc->run, sc->py, sc->cst, out + size_t(r0) * ldo,
                 shared ? shared + size_t(r0) * ldo : nullptr, ldo, bpp, w->pool};
      b.hg = t128 && patch::on(patch::moe_pf_hg) ? 1 : 0;  // P614 (gate/up writes, down reads: one layout a call)
      if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[1], s));
      if (w->cs) pf_up<true>(t128, tb, b, s);
      else pf_up<false>(t128, tb, b, s);
      if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[2], s));
      b.bq = sc->phq;
      b.bs = sc->phs;
      if (w->cs) pf_dn<true>(t128, tb, b, s);
      else pf_dn<false>(t128, tb, b, s);
      if (g_prof) CUDA_CHECK(cudaEventRecord(g_prof[3], s));
      continue;
    }
    PfArgs a{w->ex, w->gs, xr, ldx, sc->tiles, sc->meta, sc->prow, sc->rpair, sc->pcw, sc->ph, sc->py, sc->pcnt,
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


// ---- tests: one warp's mma.sync m16n8k64 kind::mxf4nvf4 (e2m1 × e2m1, ue4m3 scales per 16 k) on raw registers ------
namespace {
__global__ void k_probe_a4(const uint32_t* in, float* out) {
  const int lane = threadIdx.x;
  const uint32_t* r = in + lane * 8;  // a0 a1 a2 a3 b0 b1 sfa sfb
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "h"((uint16_t)0),
        "h"((uint16_t)0), "r"(r[7]), "h"((uint16_t)0), "h"((uint16_t)0));
  for (int i = 0; i < 4; i++) out[lane * 4 + i] = d[i];
}
}  // namespace
void moe_probe_a4(const uint32_t* regs, float* d, cudaStream_t s) {
  k_probe_a4<<<1, 32, 0, s>>>(regs, d);
  CUDA_CHECK(cudaGetLastError());
}

void moe_poison(const MoeScratch* sc, cudaStream_t s) {
  const size_t pairs = size_t(sc->max_pf) * kTopK;
  CUDA_CHECK(cudaMemsetAsync(sc->phq, 0xFF, pairs * (kI / 2), s));
  CUDA_CHECK(cudaMemsetAsync(sc->phs, 0xFF, pairs * (kI / 16), s));
}
void moe_last_xq(const MoeScratch* sc, const uint8_t** xq, const uint8_t** xs) {
  *xq = sc->last_kind == kDec ? sc->dxq : sc->pxq;
  *xs = sc->last_kind == kDec ? sc->dxs : sc->pxs;
}
const float* moe_last_logits(const MoeScratch* sc) { return sc->last_kind == kDec ? sc->dlogits : sc->plogits; }
void moe_last_phases(const MoeScratch* sc, double us[7], cudaStream_t s) {
  unsigned long long t[8];
  CUDA_CHECK(cudaMemcpyAsync(t, sc->S->ts, sizeof t, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  const int order[7] = {4, 6, 7, 5, 1, 2, 3};
  for (int i = 0; i < 7; i++) us[i] = (double(t[order[i]]) - double(t[0])) * 1e-3;
}
int moe_last_distinct(const MoeScratch* sc, cudaStream_t s) {
  int v = 0;
  if (sc->last_kind == kDec) CUDA_CHECK(cudaMemcpyAsync(&v, &sc->P->ndist, sizeof(int), cudaMemcpyDeviceToHost, s));
  else CUDA_CHECK(cudaMemcpyAsync(&v, sc->meta + 1, sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return v;
}

}  // namespace glm53f::moe
