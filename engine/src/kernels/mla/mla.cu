// mla.cu — the sparse MLA core (contract and bits: mla.h). Schedules ported from HY4's attn_core final forms (P280
// two head groups, P290 / P561 decode pieces + PDL fold, P520 prefill producer warp + 16-key tiles) and ERNIE's dsa_bmm
// (P048 decode slab loads, P093 prefill tiles), generalised to GLM's shapes (32 heads a rank, latent 512, NoPE, list
// 2051, no sink).
#include "kernels/mla/mla.h"

#include <algorithm>
#include <cstdlib>

#include "core/log.h"
#include "kernels/gemm/gemm_fmt.cuh"  // gk::act_q8_group (P628: the merge_v output quantized for o_proj)
#include "kernels/mla/mla_dev.cuh"
#include "model/patches.h"

namespace glm53f {
namespace {

using namespace mla_dev;

// ================================================================================================================
// W_UK / W_UV: Y[m][h][n] = Σ_k X[m][h][k] · W_h(k, n), X row m head h at x + m·xm + h·K, Y at y + m·ym + h·N + n.
//   TRANS (W_UK, K 256, N 512): W_h(k, n) = kvb[(512h + k)·512 + n]          (B from [k][n] rows: ldmatrix .trans)
//   !TRANS (W_UV, K 512, N 256): W_h(k, n) = kvb[(512h + 256 + n)·512 + k]   (B from [n][k] rows)
// Every output element: one m16n8k16 chain over the k16 steps in ascending order from +0, bf16 out (both kernels).
// ================================================================================================================
template <int K, int NB, bool TRANS, int XB>
struct BmmDecSmem {
  bf16 w[TRANS ? K : NB][TRANS ? NB + 8 : K + 8];
  bf16 x[XB][16][K + 8];
};

// kDec / small M: grid (H · N / NB, row blocks of rb rows), 128 threads. The CTA's whole k slab (K × NB) in shared
// memory, requested before the PDL wait (all in flight); the rows in 16-row sub-tiles (XB = 2: double buffered).
// Warp w: n8 tiles w, w + 4, … of the CTA's NB / 8.
template <int K, int NB, bool TRANS, int XB>
__global__ void __launch_bounds__(128) k_bmm_dec(const bf16* __restrict__ x, long xm, const bf16* __restrict__ kvb,
                                                 int M, int rb, bf16* __restrict__ y, long ym) {
  extern __shared__ __align__(16) uint8_t smraw[];
  auto& S = *reinterpret_cast<BmmDecSmem<K, NB, TRANS, XB>*>(smraw);
  pdl_launch();
  constexpr int N = TRANS ? kMlaLat : kMlaV, NBK = N / NB, NT = NB / 8, TPW = NT >= 4 ? NT / 4 : 1;
  const int h = blockIdx.x / NBK, n0 = (blockIdx.x % NBK) * NB;
  const int m0 = blockIdx.y * rb, m1 = min(M, m0 + rb);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  if (TRANS) {
    const bf16* src = kvb + (size_t)(512 * h) * 512 + n0;
    for (int i = tid; i < K * (NB / 8); i += 128) {
      const int k = i / (NB / 8), p = i % (NB / 8);
      cp_async16(&S.w[k][8 * p], src + (size_t)k * 512 + 8 * p, true);
    }
  } else {
    const bf16* src = kvb + (size_t)(512 * h + 256 + n0) * 512;
    for (int i = tid; i < NB * (K / 8); i += 128) {
      const int n = i / (K / 8), p = i % (K / 8);
      cp_async16(&S.w[n][8 * p], src + (size_t)n * 512 + 8 * p, true);
    }
  }
  cp_commit();
  pdl_wait();
  auto load_x = [&](int mb, int buf) {
    for (int i = tid; i < 16 * (K / 8); i += 128) {
      const int rr = i / (K / 8), p = i % (K / 8), m = mb + rr;
      const bool ok = m < m1;
      cp_async16(&S.x[buf][rr][8 * p], ok ? x + (size_t)m * xm + (size_t)h * K + 8 * p : x, ok);
    }
    cp_commit();
  };
  const int nsub = m1 > m0 ? (m1 - m0 + 15) / 16 : 0;
  if (nsub > 0) load_x(m0, 0);
  for (int si = 0; si < nsub; si++) {
    const int buf = XB == 2 ? si & 1 : 0, mb = m0 + 16 * si;
    if (XB == 2 && si + 1 < nsub) {
      load_x(mb + 16, buf ^ 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    if (warp < NT) {
      float acc[TPW][4];
#pragma unroll
      for (int j = 0; j < TPW; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < K / 16; kk++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &S.x[buf][lane & 15][16 * kk + (lane >> 4) * 8]);
#pragma unroll
        for (int j = 0; j < TPW; j++) {
          const int nt = warp + 4 * j;
          uint32_t b0, b1;
          if (TRANS) ldsm_x2_t(b0, b1, &S.w[16 * kk + (lane & 15)][8 * nt]);
          else ldsm_x2(b0, b1, &S.w[8 * nt + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
          mma_bf16(acc[j], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int j = 0; j < TPW; j++) {
        const int n = n0 + 8 * (warp + 4 * j) + 2 * t;
        const int ma = mb + g, mc = mb + g + 8;
        if (ma < m1) *reinterpret_cast<uint32_t*>(y + (size_t)ma * ym + (size_t)h * N + n) = pack2(acc[j][0], acc[j][1]);
        if (mc < m1) *reinterpret_cast<uint32_t*>(y + (size_t)mc * ym + (size_t)h * N + n) = pack2(acc[j][2], acc[j][3]);
      }
    }
    if (XB == 1 && si + 1 < nsub) {
      __syncthreads();
      load_x(mb + 16, 0);
    } else if (XB == 2) {
      __syncthreads();  // every warp done with buf before it is refilled (iteration si + 1 loads into buf ^ 1 … si + 2)
    }
  }
}

// prefill (large M): grid H · (N / 64) · ⌈M / 64⌉ in groups of kPfHG heads (column block fastest, then the group's
// head, then the row block): a group's weights (≤ 1 MiB) stay in L2 while its row blocks pass (64 heads ungrouped
// re-read 16 MiB from DRAM per row block: ×4 slower). 128 threads; CTA tile 64 rows × 64 cols, warp (wm, wn) 32 × 32
// (2 m16 × 4 n8), k in stages of 32 through a 3-stage cp.async ring. The same per-element chain as k_bmm_dec.
constexpr int kPfBK = 32, kPfST = 3, kPfHG = 4;
template <bool TRANS>
struct BmmPfSmem {
  bf16 x[kPfST][64][kPfBK + 8];
  bf16 w[kPfST][TRANS ? kPfBK : 64][TRANS ? 64 + 8 : kPfBK + 8];
};
template <bool TRANS>
__global__ void __launch_bounds__(128) k_bmm_pf(const bf16* __restrict__ x, long xm, const bf16* __restrict__ kvb,
                                                int M, bf16* __restrict__ y, long ym) {
  extern __shared__ __align__(16) uint8_t smraw[];
  auto& S = *reinterpret_cast<BmmPfSmem<TRANS>*>(smraw);
  pdl_launch();
  constexpr int K = TRANS ? kMlaNope : kMlaLat, N = TRANS ? kMlaLat : kMlaV, NBK = N / 64, KS = K / kPfBK;
  const int MB = (M + 63) / 64, nb = blockIdx.x % NBK, rest = blockIdx.x / NBK, hl = rest % kPfHG;
  const int mb = (rest / kPfHG) % MB, h = (rest / kPfHG / MB) * kPfHG + hl;
  const int n0 = nb * 64, m0 = mb * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  auto load_w = [&](int ks, int st) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int i = tid + 128 * j;
      if (TRANS) {  // 32 k rows × 8 pieces
        const int k = i >> 3, p = i & 7;
        cp_async16(&S.w[st][k][8 * p], kvb + (size_t)(512 * h + kPfBK * ks + k) * 512 + n0 + 8 * p, true);
      } else {  // 64 n rows × 4 pieces
        const int n = i >> 2, p = i & 3;
        cp_async16(&S.w[st][n][8 * p], kvb + (size_t)(512 * h + 256 + n0 + n) * 512 + kPfBK * ks + 8 * p, true);
      }
    }
  };
  auto load_x = [&](int ks, int st) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int i = tid + 128 * j, rr = i >> 2, p = i & 3, m = m0 + rr;
      const bool ok = m < M;
      cp_async16(&S.x[st][rr][8 * p], ok ? x + (size_t)m * xm + (size_t)h * K + kPfBK * ks + 8 * p : x, ok);
    }
  };
  // weights before the wait, rows after it (stage groups: 0 = w0 · w1 · x0, 1 = x1, then one group a stage)
  load_w(0, 0);
  load_w(1, 1);
  pdl_wait();
  load_x(0, 0);
  cp_commit();
  load_x(1, 1);
  cp_commit();
  float acc[2][4][4];
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 4; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  for (int ks = 0; ks < KS; ks++) {
    const int st = ks % kPfST;
    cp_wait<1>();
    __syncthreads();  // stage ks visible; stage ks − 1 free everywhere
    if (ks + 2 < KS) {
      load_w(ks + 2, (ks + 2) % kPfST);
      load_x(ks + 2, (ks + 2) % kPfST);
    }
    cp_commit();
#pragma unroll
    for (int k2 = 0; k2 < kPfBK / 16; k2++) {
      uint32_t a[2][4], b[4][2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++)
        ldsm_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &S.x[st][32 * wm + 16 * mt + (lane & 15)][16 * k2 + (lane >> 4) * 8]);
#pragma unroll
      for (int jp = 0; jp < 2; jp++) {
        if (TRANS)
          ldsm_x4_t(b[2 * jp][0], b[2 * jp][1], b[2 * jp + 1][0], b[2 * jp + 1][1],
                    &S.w[st][16 * k2 + (lane & 15)][32 * wn + 16 * jp + (lane >> 4) * 8]);
        else
          ldsm_x4(b[2 * jp][0], b[2 * jp][1], b[2 * jp + 1][0], b[2 * jp + 1][1],
                  &S.w[st][32 * wn + 16 * jp + (lane & 7) + ((lane >> 4) << 3)][16 * k2 + ((lane >> 3) & 1) * 8]);
      }
#pragma unroll
      for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++) mma_bf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[nt][0], b[nt][1]);
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int n = n0 + 32 * wn + 8 * nt + 2 * t;
      const int ma = m0 + 32 * wm + 16 * mt + g, mc = ma + 8;
      if (ma < M) *reinterpret_cast<uint32_t*>(y + (size_t)ma * ym + (size_t)h * N + n) = pack2(acc[mt][nt][0], acc[mt][nt][1]);
      if (mc < M) *reinterpret_cast<uint32_t*>(y + (size_t)mc * ym + (size_t)h * N + n) = pack2(acc[mt][nt][2], acc[mt][nt][3]);
    }
}

// ================================================================================================================
// Attention. Both kinds: 32 heads a CTA (a head pair of the call's H), two 16-head groups of 4 warps taking turns on
// the tensor cores. Key rows land in a bf16 tile buffer (row stride kRS); an fp8 cache row (528 B) lands in the upper
// half of its slot (bytes 512…1039) and is expanded in place to the exact bf16 values e4m3 · s (dequant_row) before
// any MMA reads it — so an fp8 cache gives the same bits as a bf16 cache holding those values.
// ================================================================================================================
constexpr int kKT = 32;                                  // kDec: keys a tile
constexpr int kRS = kMlaLat + 8;                         // smem key row stride (bf16): conflict-free ldmatrix
constexpr int kMaxCh = (kMlaLd + kMlaChunk - 1) / kMlaChunk;  // 17 (as for 2051 entries)
constexpr int kListPad = (kMlaList + 7) / 8 * 8;  // compacted keys (≤ kMlaList valid entries a row)
constexpr int kSlab = 16 * kMlaLat + 32;                 // a 16-head group's partial: o [16][512], m [16], l [16]
constexpr int kSlot = 2 * kSlab + 4;                     // a (row, pair, chunk) slot: both groups + header
constexpr int kPieceRows = 23;                           // row · head pairs that may be cut into pieces (workspace)
constexpr float kC = float(1.4426950408889634 * 0.0625);  // log2 e / 16 (scale · log2 e, one fp32)
static_assert(kRS * 2 == 512 + kMlaRowFp8, "an fp8 row fills the upper half of a bf16 row slot");

struct DecSmem {
  bf16 k[2][kKT][kRS];
  float s[2][2][16][kKT + 1];  // [group][k-half][head][key]
  bf16 p[2][16][kKT + 8];
  float f[2][16], fa[2][16], fb[2][16];
  int fm[2][16];
  int key[kListPad];  // the row's compacted cache rows
  int cs[kMaxCh + 2];
  int wcnt[8];
  uint64_t full[2];
};

struct AttnP {
  const bf16* q;
  int H, npr;  // heads of q_lat a row, head pairs (H / 32)
  const int* list;
  const int* cnt;
  int ld, nch;
  const int* slot;
  MlaCache c;
  bf16* o;
  float* o32;
  void* part;
  bool part_bf16;
  float* lse;
  int M, G;
  float* ws;
};

// local cache row of token t of slot, or −1 (another rank's token under the position split)
__device__ __forceinline__ int cache_row(const MlaCache& c, int slot, int t) {
  if (c.split == 2) {
    if (((t >> 8) & 1) != c.rank) return -1;
    t = ((t >> 9) << 8) | (t & 255);
  }
  if (c.table) {
    const int pg = __ldg(c.table + (size_t)slot * c.ld_table + (t >> c.page_shift));
    return (pg << c.page_shift) | (t & ((1 << c.page_shift) - 1));
  }
  return int((long)slot * c.slot_rows + t);
}

// 8 e4m3 codes × the tile's pow2 scale → 8 bf16 (exact: e4m3 → f16 → f32, × 2^k, ≤ 4 significant bits)
__device__ __forceinline__ uint4 deq8(uint2 x, float sc) {
  const uint32_t w[2] = {x.x, x.y};
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t((w[i] >> (16 * j)) & 0xFFFFu), __NV_E4M3);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
      o[2 * i + j] = pack2(__fmul_rn(f.x, sc), __fmul_rn(f.y, sc));
    }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
// one warp expands one row slot in place: fp8 bytes [512, 1024) + scales [1024, 1040) → bf16 [0, 1024). All reads of
// the row happen before any write (__syncwarp); rows are disjoint.
__device__ __forceinline__ void dequant_row(bf16* rowp, int lane) {
  uint8_t* b = reinterpret_cast<uint8_t*>(rowp);
  const uint2 x0 = *reinterpret_cast<const uint2*>(b + 512 + 8 * lane);
  const uint2 x1 = *reinterpret_cast<const uint2*>(b + 512 + 256 + 8 * lane);
  const float s0 = *reinterpret_cast<const float*>(b + 1024 + 4 * (lane >> 4));
  const float s1 = *reinterpret_cast<const float*>(b + 1032 + 4 * (lane >> 4));
  __syncwarp();
  const uint4 y0 = deq8(x0, s0), y1 = deq8(x1, s1);
  *reinterpret_cast<uint4*>(b + 16 * lane) = y0;
  *reinterpret_cast<uint4*>(b + 512 + 16 * lane) = y1;
  __syncwarp();
}

// the output of (row r, head h, dims d, d + 1): x = the normalized o; final (bf16 / fp32) or partial
__device__ __forceinline__ void store2(const AttnP& P, int r, int h, int d, float x0, float x1) {
  const size_t i = ((size_t)r * P.H + h) * kMlaLat + d;
  if (P.part) {
    if (P.part_bf16) *reinterpret_cast<uint32_t*>(static_cast<bf16*>(P.part) + i) = pack2(x0, x1);
    else *reinterpret_cast<float2*>(static_cast<float*>(P.part) + i) = make_float2(x0, x1);
    return;
  }
  if (P.o) *reinterpret_cast<uint32_t*>(P.o + i) = pack2(x0, x1);
  if (P.o32) *reinterpret_cast<float2*>(P.o32 + i) = make_float2(x0, x1);
}
__device__ __forceinline__ void store_lse(const AttnP& P, int r, int h, float m, float l) {
  if (P.lse) P.lse[(size_t)r * P.H + h] = m == -INFINITY ? -INFINITY : __fadd_rn(m, log2f(l));
}

// kDec: grid (row, head pair, piece) row-major, 256 threads. Piece pc: chunks [cb, ce); piece 0 folds as it goes, the
// others store chunk partials. FP8: group 0 expands each tile in place (the next one during group 1's P·V).
template <bool FP8>
__global__ void __launch_bounds__(256, 1) k_dec(AttnP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  DecSmem& S = *reinterpret_cast<DecSmem*>(smraw);
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  pdl_wait();
  constexpr int RB = FP8 ? kMlaRowFp8 : kMlaRowBf16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int G = P.G, pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % P.npr, r = rp / P.npr, nch = P.nch;
  const int slot = __ldg(P.slot + r);
  const int hb = 32 * pr + 16 * grp;  // the group's first head
  float* const wrow = P.ws + (size_t)rp * (nch + 1) * kSlot;
  const uint8_t* const kvb = static_cast<const uint8_t*>(P.c.kv);

  const int nt = wg >> 1, kh = wg & 1;  // QK: heads 8nt … of the group, dims 256kh …
  uint32_t qb[16][2];
  {
    const bf16* qr = P.q + ((size_t)r * P.H + hb + 8 * nt + g) * kMlaLat + 256 * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 16; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  {  // compaction of the list in order (every round's entries requested at once); cs[c] = valid entries before chunk c
    const int ld = P.ld, nv = P.cnt ? min(ld, __ldg(P.cnt + r)) : ld;  // entries ≥ nv: −1 (not read)
    const int* lr = P.list + (size_t)r * ld;
    constexpr int kR = (kMlaLd + 255) / 256;
    int codes[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int i = k * 256 + tid;
      const int tp = i < nv ? __ldg(lr + i) : -1;
      codes[k] = tp < 0 ? -1 : cache_row(P.c, slot, tp);
    }
    int base = 0;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * 256;
      if (bb >= ld) break;
      const int i = bb + tid;
      const int code = codes[k];
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.key[pre] = code;
      if (i < ld && i % kMlaChunk == 0) S.cs[i / kMlaChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) {
      S.cs[nch] = base;
      mb_init(&S.full[0], 128), mb_init(&S.full[1], 128);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
  }
  // piece j starts at the first chunk whose keys start at ≥ ⌈j · total / G⌉; the last piece ends at nch
  const int total = S.cs[nch];
  auto start = [&](int j) {
    if (j == 0) return 0;
    if (j >= G) return nch;
    const int k = (j * total + G - 1) / G;
    int c = 0;
    while (c < nch && S.cs[c] < k) c++;
    return c;
  };
  const int cb = start(pc), ce = start(pc + 1);
  if (pc > 0 && tid < 32)  // the piece's empty chunks: m = −inf (the fold skips them)
    for (int c = cb; c < ce; c++)
      if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (tid >> 4) * kSlab + 16 * kMlaLat + (tid & 15)] = -INFINITY;

  int cc = cb;
  while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < ce ? S.cs[cc] : 0;
  auto issue = [&](int o, int n, int buf) {  // group 1: the tile's 32 rows (rows ≥ n zero-filled)
    if (FP8) {  // 33 pieces of 16 B a row into the slot's upper half
      for (int i = gt; i < kKT * (RB / 16); i += 128) {
        const int kk = i / (RB / 16), p = i - kk * (RB / 16);
        const bool ok = kk < n;
        const uint8_t* src = ok ? kvb + (size_t)S.key[o + kk] * RB + 16 * p : kvb;
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + 512 + 16 * p, src, ok);
      }
    } else {
      const int p0 = (gt & 7) * 8;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int kk = (gt >> 3) + 16 * hh;
        const bool ok = kk < n;
        const bf16* src = ok ? reinterpret_cast<const bf16*>(kvb + (size_t)S.key[o + kk] * RB) + p0 : P.q;
        bf16* dst = &S.k[buf][kk][p0];
#pragma unroll
        for (int j = 0; j < 8; j++) cp_async16(dst + 64 * j, ok ? src + 64 * j : src, ok);
      }
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sm(&S.full[buf])) : "memory");
  };
  auto expand = [&](int buf, int use) {  // FP8, group 0: wait for the tile, expand its 32 rows (zero rows → 0)
    mb_wait(&S.full[buf], use & 1);
    for (int kk = wg; kk < kKT; kk += 4) dequant_row(&S.k[buf][kk][0], lane);
    __threadfence_block();
    bar_sync(3, 128);
  };
  if (cc < ce && grp == 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);
  if (FP8 && cc < ce && grp == 0) expand(0, 0);

  float o[16][4], ac[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;  // softmax: head sh, keys sl + 8i
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;  // my turn, the other group's turn, my group
  if (cc < ce && grp == 1) bar_arrive(1, 256);        // G0 starts

  for (int ti = 0; cc < ce; ti++) {
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < ce && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < ce ? S.cs[ncc] : 0;
    }
    if (grp == 1 && ncc < ce) {
      if (ti > 0) bar_sync(bg, 128);  // the group's P·V of tile ti − 1 done (G0's came before it)
      issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    }
    bar_sync(bt, 256);  // my turn (QK)
    if (!FP8) mb_wait(&S.full[buf], (ti >> 1) & 1);  // (FP8: group 0 expanded it, ordered by the turns)
    {  // Sᵀ partials (dims 256kh …) of keys 0…31 (two m16 tiles) × heads 8nt …
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      if (n > 16) {
#pragma unroll
        for (int kk = 0; kk < 16; kk++)
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][256 * kh + 16 * kk + (lane >> 4) * 8]);
            mma_bf16(acc[mt], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
          }
      } else {  // keys 16…31 are padding: their scores are never read
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[buf][(lane & 15)][256 * kh + 16 * kk + (lane >> 4) * 8]);
          mma_bf16(acc[0], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
        }
      }
      const int hh = 8 * nt + 2 * t;
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int key = 16 * mt + g;
        S.s[grp][kh][hh][key] = acc[mt][0], S.s[grp][kh][hh + 1][key] = acc[mt][1];
        S.s[grp][kh][hh][key + 8] = acc[mt][2], S.s[grp][kh][hh + 1][key + 8] = acc[mt][3];
      }
    }
    bar_arrive(bo, 256);
    bar_sync(bg, 128);
    {  // online softmax of head sh over the tile (8 lanes a head)
      float sc[4], p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = sl + 8 * i;
        sc[i] = j < n ? __fmul_rn(__fadd_rn(S.s[grp][0][sh][j], S.s[grp][1][sh][j]), kC) : -INFINITY;
      }
      float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
      const float mn = fmaxf(m, mx);
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = ex2(__fsub_rn(sc[i], mn));
      const float fac = ex2(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, x));
      l = __fadd_rn(__fmul_rn(l, fac), sum);
      m = mn;
#pragma unroll
      for (int i = 0; i < 4; i++) S.p[grp][sh][sl + 8 * i] = __float2bfloat16_rn(p[i]);
      if (sl == 0) S.f[grp][sh] = fac;
      if (lastt) {
        if (pc == 0) {
          const Fold fd = fold_ml(am, al, m, l);
          if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        } else if (sl == 0) {  // the chunk's partial m, l
          float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
          w[16 * kMlaLat + sh] = m, w[16 * kMlaLat + 16 + sh] = l;
        }
        m = -INFINITY, l = 0.f;
      }
    }
    bar_sync(bt, 256);  // my turn again (and the group's P complete)
    {  // o = o·f + P·V: warp → dims 128·wg …, the group's 16 heads
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[2][4];
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++)
        ldsm_x4(pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], &S.p[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
#pragma unroll
      for (int jh = 0; jh < 2; jh++)
#pragma unroll
        for (int ks = 0; ks < kKT / 16; ks++)
#pragma unroll
          for (int j = 8 * jh; j < 8 * jh + 8; j++) {
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][128 * wg + 8 * j]);
            mma_bf16(o[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
          }
    }
    if (!(grp == 1 && ncc >= ce)) bar_arrive(bo, 256);
    if (lastt) {
      if (pc == 0) {  // fold_o per head
        const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]};
        const Fold f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
        for (int j = 0; j < 16; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        }
      } else {  // the chunk's partial o
        float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int d = 128 * wg + 8 * j + 2 * t;
          __stcg(reinterpret_cast<float2*>(w + g * kMlaLat + d), make_float2(o[j][0], o[j][1]));
          __stcg(reinterpret_cast<float2*>(w + (g + 8) * kMlaLat + d), make_float2(o[j][2], o[j][3]));
        }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    }
    // FP8: group 0 expands the next tile while group 1 runs this tile's P·V (other buffer)
    if (FP8 && grp == 0 && ncc < ce) expand(buf ^ 1, (ti + 1) >> 1);
    cc = ncc, off = noff;
  }
  if (pc > 0) return;
  if (G == 1) {  // the whole row: o / l (and the lse)
    bar_sync(bg, 128);  // the group's last fold factors read
    if (sl == 0) {
      S.fa[grp][sh] = al, S.fm[grp][sh] = am == -INFINITY;
      store_lse(P, r, hb + sh, am, al);
    }
    bar_sync(bg, 128);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int d = 128 * wg + 8 * j + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        const float lh = S.fa[grp][h];
        const bool none = S.fm[grp][h];
        store2(P, r, hb + h, d, none ? 0.f : __fdiv_rn(ac[j][2 * hf], lh), none ? 0.f : __fdiv_rn(ac[j][2 * hf + 1], lh));
      }
    }
    return;
  }
  // piece 0: its state (the fold's prefix over chunks 0 … ce − 1) and ce
  float* w = wrow + grp * kSlab;
  if (sl == 0) w[16 * kMlaLat + sh] = am, w[16 * kMlaLat + 16 + sh] = al;
  if (tid == 0) reinterpret_cast<int*>(wrow)[2 * kSlab] = ce;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    __stcg(reinterpret_cast<float2*>(w + g * kMlaLat + d), make_float2(ac[j][0], ac[j][1]));
    __stcg(reinterpret_cast<float2*>(w + (g + 8) * kMlaLat + d), make_float2(ac[j][2], ac[j][3]));
  }
}

// the fold's rest of one (row, head): grid (row · head pair) · 32, 128 threads × 4 dims — from piece 0's state,
// fold_ml over the stored chunks in order, fold_o of each dim in the same order, then o / l (and the lse). A
// programmatic dependent of k_dec.
__global__ void __launch_bounds__(128) k_dec_fold(AttnP P) {
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, h32 = blockIdx.x % 32, rp = blockIdx.x / 32, grp = h32 >> 4, h = h32 & 15;
  const int pr = rp % P.npr, r = rp / P.npr, nch = P.nch;
  const float* wrow = P.ws + (size_t)rp * (nch + 1) * kSlot;
  const int ce = __ldcg(reinterpret_cast<const int*>(wrow) + 2 * kSlab);
  const float* w0 = wrow + grp * kSlab;
  float fm_ = __ldcg(w0 + 16 * kMlaLat + h), fl_ = __ldcg(w0 + 16 * kMlaLat + 16 + h);
  float4 v = __ldcg(reinterpret_cast<const float4*>(w0 + h * kMlaLat + 4 * tid));
  float mm[kMaxCh], ll[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch) {
      const float* wc = wrow + (size_t)(1 + c) * kSlot + grp * kSlab;
      mm[c] = __ldcg(wc + 16 * kMlaLat + h);
      ll[c] = __ldcg(wc + 16 * kMlaLat + 16 + h);
    }
  Fold fd[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch) fd[c] = fold_ml(fm_, fl_, mm[c], ll[c]);
  float4 x[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch && fd[c].mode != 2)
      x[c] = __ldcg(reinterpret_cast<const float4*>(wrow + (size_t)(1 + c) * kSlot + grp * kSlab + h * kMlaLat + 4 * tid));
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch && fd[c].mode != 2) {
      v.x = fold_o(v.x, x[c].x, fd[c]), v.y = fold_o(v.y, x[c].y, fd[c]);
      v.z = fold_o(v.z, x[c].z, fd[c]), v.w = fold_o(v.w, x[c].w, fd[c]);
    }
  const bool none = fm_ == -INFINITY;
  const int hh = 32 * pr + h32;
  if (tid == 0) store_lse(P, r, hh, fm_, fl_);
  store2(P, r, hh, 4 * tid, none ? 0.f : __fdiv_rn(v.x, fl_), none ? 0.f : __fdiv_rn(v.y, fl_));
  store2(P, r, hh, 4 * tid + 2, none ? 0.f : __fdiv_rn(v.z, fl_), none ? 0.f : __fdiv_rn(v.w, fl_));
}

// ================================================================================================================
// Attention, kPrefill: grid (row, head pair), two 16-head groups of 4 consumer warps (P280's turns) + a producer
// warp (key rows by TMA bulk copies, L2 evict_last, into 4 tile buffers of 16 keys; full / empty mbarriers) + FP8:
// two expander warps (tile b's rows in place after full[b], then ready[b] for the consumers).
// ================================================================================================================
namespace pf {
constexpr int KT = 16, NB = 4;
template <bool FP8>
constexpr int threads() { return FP8 ? 352 : 288; }

struct Smem {
  bf16 k[NB][KT][kRS];
  float s[2][4][16][KT + 4];  // [group][dims quarter][head][key]
  bf16 p[2][16][KT + 8];
  float f[2][16];             // the tile's 2^(ref' − ref) per head
  float fin[2][16];           // final: the scale per head
  int key[kListPad];
  int wcnt[11], nkey;
  int n[NB];                  // keys of the tile in buffer b (0: the row's end)
  uint64_t full[NB], empty[NB], ready[NB];
};

template <bool FP8>
__global__ void __launch_bounds__(threads<FP8>(), 1) k_pf(AttnP P) {
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  pdl_launch();
  constexpr int kThr = threads<FP8>(), RB = FP8 ? kMlaRowFp8 : kMlaRowBf16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int pr = blockIdx.x % P.npr, r = blockIdx.x / P.npr;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], 1), mb_init(&S.empty[b], 8), mb_init(&S.ready[b], 64);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  pdl_wait();
  const int slot = __ldg(P.slot + r);
  const uint8_t* const kvb = static_cast<const uint8_t*>(P.c.kv);

  // consumers: Q fragments first (in flight during the list compaction)
  const int grp = (warp >> 2) & 1, wg = warp & 3, kq = wg;  // QK: dims 128·kq …, the tile's 16 keys
  const int hb = 32 * pr + 16 * grp;
  uint32_t qb[2][8][2];
  if (warp < 8) {
    const bf16* q0 = P.q + ((size_t)r * P.H + hb + g) * kMlaLat + 128 * kq + 2 * t;
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int kk = 0; kk < 8; kk++)
        qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 8 * nt * kMlaLat + 16 * kk)),
        qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 8 * nt * kMlaLat + 16 * kk + 8));
  }

  {  // compaction of the list (all threads; each ≤ 8 consecutive entries, in list order)
    const int* lr = P.list + (size_t)r * P.ld;
    const int nv = P.cnt ? min(P.ld, __ldg(P.cnt + r)) : P.ld;  // entries ≥ nv: −1 (not read)
    const int ept = (P.ld + kThr - 1) / kThr, e0 = tid * ept;
    int c[8], cnt = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int i = e0 + k;
      c[k] = -1;
      if (k < ept && i < nv) {
        const int tp = __ldcs(lr + i);
        c[k] = tp < 0 ? -1 : cache_row(P.c, slot, tp);
      }
      cnt += c[k] >= 0;
    }
    int inc = cnt;  // warp inclusive scan
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, x);
      if (lane >= x) inc += v;
    }
    if (lane == 31) S.wcnt[warp] = inc;
    __syncthreads();
    int pre = inc - cnt;
    for (int w = 0; w < warp; w++) pre += S.wcnt[w];
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (c[k] >= 0) S.key[pre++] = c[k];
    if (tid == kThr - 1) S.nkey = pre;
  }
  __syncthreads();

  if (warp == 8) {  // producer: tile ti → buffer ti % NB, after the consumers released tile ti − NB
    const int nk = S.nkey;
    const uint64_t pol = pol_last();
    for (int ti = 0;; ti++) {
      const int b = ti % NB, e = ti * KT;
      const int n = max(0, min(KT, nk - e));
      const int code = lane < n ? S.key[e + lane] : -1;
      if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
      if (n > 0 && n < KT) {  // the row's last tile: rows n … 15 zero (read by the MMAs, P = 0 there)
        for (int i = lane; i < (KT - n) * (kMlaLat / 8); i += 32) {
          const int kk = n + i / (kMlaLat / 8), part = i % (kMlaLat / 8);
          *reinterpret_cast<uint4*>(&S.k[b][kk][part * 8]) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      __syncwarp();
      if (lane == 0) {
        S.n[b] = n;
        mb_expect(&S.full[b], uint32_t(n) * RB);
      }
      __syncwarp();
      if (lane < n)
        bulk_row<RB>(reinterpret_cast<uint8_t*>(&S.k[b][lane][0]) + (FP8 ? 512 : 0), kvb + (size_t)code * RB, &S.full[b],
                     pol);
      if (n == 0) return;
    }
  }
  if (FP8 && warp >= 9) {  // expanders: rows 8·(warp − 9) … of each tile, then ready[b]
    const int r0 = 8 * (warp - 9);
    for (int ti = 0;; ti++) {
      const int b = ti % NB;
      mb_wait(&S.full[b], (ti / NB) & 1);
      const int n = S.n[b];
      for (int kk = r0; kk < r0 + 8 && kk < n; kk++) dequant_row(&S.k[b][kk][0], lane);
      mb_arrive(&S.ready[b]);
      if (n == 0) return;
    }
  }

  // consumers
  float o[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const int sh = 4 * wg + ((lane >> 2) & 3), kg = lane & 3;  // softmax (lanes 0…15): head sh, keys 4·kg …
  float m = -INFINITY, l = 0.f, rp = -INFINITY;               // max, sum (against m), o's reference
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;
  if (grp == 1) bar_arrive(1, 256);  // G0 starts

  for (int ti = 0;; ti++) {
    const int b = ti % NB;
    bar_sync(bt, 256);  // my turn (QK)
    mb_wait(FP8 ? &S.ready[b] : &S.full[b], (ti / NB) & 1);
    const int n = S.n[b];
    if (n == 0) {
      if (grp == 0) bar_arrive(bo, 256);  // G1's turn to see the end
      break;
    }
    {  // Sᵀ partial (dims 128·kq …) of the tile's keys × the group's heads; K fragments two k16 steps ahead
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      const bf16* kr = &S.k[b][lane & 15][128 * kq + (lane >> 4) * 8];
      uint32_t a[3][4];
      ldsm_x4(a[0][0], a[0][1], a[0][2], a[0][3], kr);
      ldsm_x4(a[1][0], a[1][1], a[1][2], a[1][3], kr + 16);
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        if (kk + 2 < 8) {
          uint32_t* an = a[(kk + 2) % 3];
          ldsm_x4(an[0], an[1], an[2], an[3], kr + 16 * (kk + 2));
        }
        const uint32_t* ak = a[kk % 3];
        mma_bf16(acc[0], ak[0], ak[1], ak[2], ak[3], qb[0][kk][0], qb[0][kk][1]);
        mma_bf16(acc[1], ak[0], ak[1], ak[2], ak[3], qb[1][kk][0], qb[1][kk][1]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const int hh = 8 * nt + 2 * t;
        S.s[grp][kq][hh][g] = acc[nt][0], S.s[grp][kq][hh + 1][g] = acc[nt][1];
        S.s[grp][kq][hh][g + 8] = acc[nt][2], S.s[grp][kq][hh + 1][g + 8] = acc[nt][3];
      }
    }
    bar_arrive(bo, 256);  // the other group's turn
    bar_sync(bg, 128);    // the group's scores complete
    if (lane < 16) {      // online softmax: head sh of the group, keys 4·kg … 4·kg + 3 (4 lanes a head)
      float sc[4], p[4];
      {
        const float4 a0 = *reinterpret_cast<const float4*>(&S.s[grp][0][sh][4 * kg]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.s[grp][1][sh][4 * kg]);
        const float4 a2 = *reinterpret_cast<const float4*>(&S.s[grp][2][sh][4 * kg]);
        const float4 a3 = *reinterpret_cast<const float4*>(&S.s[grp][3][sh][4 * kg]);
        const float x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
        const float x2[4] = {a2.x, a2.y, a2.z, a2.w}, x3[4] = {a3.x, a3.y, a3.z, a3.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
          sc[i] = 4 * kg + i < n ? __fmul_rn(__fadd_rn(__fadd_rn(x0[i], x1[i]), __fadd_rn(x2[i], x3[i])), kC)
                                 : -INFINITY;
      }
      float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0x0000ffffu, mt, 2));
      const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = ex2(__fsub_rn(sc[i], ref));
      const float up = ex2(__fsub_rn(rp, ref)), dn = ex2(__fsub_rn(ref, mn)), fac = ex2(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0x0000ffffu, sum, 2));
      l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
      m = mn, rp = ref;
      *reinterpret_cast<uint2*>(&S.p[grp][sh][4 * kg]) = make_uint2(pack2(p[0], p[1]), pack2(p[2], p[3]));
      if (kg == 0) S.f[grp][sh] = up;
    }
    bar_sync(bt, 256);  // my turn again (P·V; the group's P complete)
    {
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[4];
      ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
      const bf16* vr = &S.k[b][lane & 15][128 * wg + (lane >> 4) * 8];
      uint32_t v[3][4];
      ldsm_x4_t(v[0][0], v[0][1], v[0][2], v[0][3], vr);
      ldsm_x4_t(v[1][0], v[1][1], v[1][2], v[1][3], vr + 16);
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        if (jj + 2 < 8) {
          uint32_t* vn = v[(jj + 2) % 3];
          ldsm_x4_t(vn[0], vn[1], vn[2], vn[3], vr + 16 * (jj + 2));
        }
        const uint32_t* vc = v[jj % 3];
        mma_bf16(o[2 * jj], pa[0], pa[1], pa[2], pa[3], vc[0], vc[1]);
        mma_bf16(o[2 * jj + 1], pa[0], pa[1], pa[2], pa[3], vc[2], vc[3]);
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&S.empty[b]);  // this warp is done with buffer b
    bar_arrive(bo, 256);                    // the other group's turn
  }

  // output: o · (2^(ref − m) / l) a head (no keys: 0), and the lse
  if (lane < 16 && kg == 0) {
    S.fin[grp][sh] = m == -INFINITY ? 0.f : __fdiv_rn(ex2(__fsub_rn(rp, m)), l);
    store_lse(P, r, hb + sh, m, l);
  }
  bar_sync(bg, 128);
  const float c0 = S.fin[grp][g], c1 = S.fin[grp][g + 8];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float c = hf ? c1 : c0;
      store2(P, r, hb + g + 8 * hf, d, __fmul_rn(o[j][2 * hf], c), __fmul_rn(o[j][2 * hf + 1], c));
    }
  }
}
}  // namespace pf

#include "kernels/mla/p630_pf.cuh"
#include "kernels/mla/p633_dec.cuh"

// ================================================================================================================
// Attention with FP8 Q and P (the default on an fp8 cache, both kinds) — upstream's math on GB10: FlashInfer 0.7.4
// (the version upstream vLLM @1b9e16f pins) include/flashinfer/attention/sparse_mla_sm120, GLM53_NOPE (528-byte rows,
// ARBITRARY_FP32 scales): compute/q_stage.cuh quantize_q_to_smem, compute/scale_mma.cuh, kernels/dsv32_fp8/decode.cuh,
// kernels/fp8_prefill/prefill_sg.cuh.
//   Q (per head and 128-dim tile b): s_q = pow2 at or above max(amax_b, 1e-4) / 448 (exponent bits, mantissa
//     carried up), q8 = cvt.rn.satfinite.e4m3(q · (1 / s_q))
//   scores: per tile b an e4m3 MMA chain Σ q8·k8 (fp32), qk = (((0 + acc0·s_q0·s_k0) + acc1·…) + acc2·…) + acc3·…,
//     s2 = qk · (log2 e / 16)     (s_k: the cache row's fp32 tile scales; upstream: q scale in the block-scaled MMA,
//     the K selector unit for ARBITRARY_FP32, the K scale in the commit — the same products)
//   P (per block of 64 keys = upstream's BI): w = 2^(s2 − m') (m' the running max after the block); per head and
//     128-dim V chunk c: sc = max(max_key w·s_k,c, 1e-10) / 448; wn = (w · s_k,c) · (1 / sc), clamped to ±448;
//     hi = e4m3(wn), lo = e4m3(wn − hi) (ARBITRARY_FP32's two passes); xv = Σ_key (hi + lo)·k8 (e4m3 MMAs, fp32);
//     o = o·2^(m − m') + xv · sc;  l = l·2^(m − m') + Σ w (unquantized)
// Free (our fixed rules, mla.h "Bits"): MMA accumulation order, ex2.approx, kDec's chunks of 128 list entries (online
// softmax from a fresh state per chunk, partials folded in chunk order: a 64-key block never crosses a chunk, and with
// the indexer's lists (valid entries first) the blocks are upstream's 64-position blocks), the kPrefill kind running the
// same kernel with one CTA a (row, head pair) (G = 1).
// Schedule: grid (row, head pair, piece) as k_dec, 256 threads = two 16-head groups taking turns (QK warp: 16 keys ×
// the group's 16 heads × 512 dims; P·V warp: V chunk wg × 16 heads, its P fragments quantized in registers before
// its turn); the tile's 64 rows stay e4m3 in shared memory (528-byte stride: conflict-free ldmatrix), V's B fragments
// by byte selects (upstream's d2_load_b_fp8); group 1 compacts each chunk's entries just before issuing it (the next
// chunk's list entries and page lookups requested one chunk ahead).
// ================================================================================================================
namespace q8 {
constexpr int QT = 64;            // keys a tile = the P block
constexpr int RS = kMlaRowFp8;    // smem row stride (bytes) of key rows and q8 rows
constexpr int WS = QT + 4;        // w row stride (floats)

struct Smem {
  uint8_t k[2][QT][RS];
  uint8_t q[32][RS];
  float qs[32][4];
  float w[2][16][WS];     // [group][head][key]: s2, then w
  float sc[2][4][16];     // P scale [group][V chunk][head]
  float f[2][16], fa[2][16], fb[2][16];
  int fm[2][16];
  int ck[kMlaChunk];      // the chunk being issued: compacted cache rows
  int cs[kMaxCh + 2];
  int wcnt[8];
  uint64_t full[2];
};

__device__ __forceinline__ void mma_fp8(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 floats → 4 e4m3 (byte 0 = a), cvt.rn.satfinite (upstream cvt_e4m3x4)
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return uint32_t(lo) | (uint32_t(hi) << 16);
}
__device__ __forceinline__ float4 e4m3x4_to_f(uint32_t v) {
  uint32_t ab, cd;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ab) : "h"(uint16_t(v)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(cd) : "h"(uint16_t(v >> 16)));
  const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&ab));
  const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&cd));
  return make_float4(x.x, x.y, y.x, y.y);
}
__device__ __forceinline__ float clamp448(float x) { return fmaxf(-448.f, fminf(448.f, x)); }
// two limbs of 4 P values (upstream quantize_e4m3_byte / quantize_e4m3_residual_byte)
__device__ __forceinline__ void p_limbs(float4 x, uint32_t& hi, uint32_t& lo) {
  x.x = clamp448(x.x), x.y = clamp448(x.y), x.z = clamp448(x.z), x.w = clamp448(x.w);
  hi = e4m3x4(x.x, x.y, x.z, x.w);
  const float4 h = e4m3x4_to_f(hi);
  lo = e4m3x4(clamp448(__fsub_rn(x.x, h.x)), clamp448(__fsub_rn(x.y, h.y)), clamp448(__fsub_rn(x.z, h.z)),
              clamp448(__fsub_rn(x.w, h.w)));
}
// V's B fragment of an m16n8k32 at dim d: keys kb + 4t … kb + 4t + 3 (b0) and kb + 16 + 4t … (b1), byte selects of
// 32-bit row loads (upstream d2_load_b_fp8)
__device__ __forceinline__ void v_frag(uint32_t& b0, uint32_t& b1, const uint8_t* k, int kb, int d, int t) {
  const int db = d & ~3;
  const uint32_t sel = ((4 + (d & 3)) << 4) | (d & 3);
  uint32_t r[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    r[i] = *reinterpret_cast<const uint32_t*>(k + (kb + 4 * t + i) * RS + db);
    r[4 + i] = *reinterpret_cast<const uint32_t*>(k + (kb + 16 + 4 * t + i) * RS + db);
  }
  uint32_t t0, t1, t2, t3;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t0) : "r"(r[0]), "r"(r[1]), "r"(sel));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t1) : "r"(r[2]), "r"(r[3]), "r"(sel));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(b0) : "r"(t0), "r"(t1));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t2) : "r"(r[4]), "r"(r[5]), "r"(sel));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t3) : "r"(r[6]), "r"(r[7]), "r"(sel));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(b1) : "r"(t2), "r"(t3));
}

__global__ void __launch_bounds__(256, 1) k_q8(AttnP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int G = P.G, pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % P.npr, r = rp / P.npr, nch = P.nch;
  const int slot = __ldg(P.slot + r);
  const int hb = 16 * grp;  // the group's first head within the pair
  float* const wrow = P.ws + (size_t)rp * (nch + 1) * kSlot;
  const uint8_t* const kvb = static_cast<const uint8_t*>(P.c.kv);
  const int ld = P.ld, nv = P.cnt ? min(ld, __ldg(P.cnt + r)) : ld;  // entries ≥ nv: −1 (not read)
  const int* lr = P.list + (size_t)r * ld;

  {  // Q of the pair's 32 heads → e4m3 + pow2 scale per (head, 128 dims); half a warp a tile
    const bf16* qp = P.q + ((size_t)r * P.H + 32 * pr) * kMlaLat;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int v = k * 256 + tid, h = v >> 6, d0 = (v & 63) * 8;
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(qp + (size_t)h * kMlaLat + d0));
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float x[8];
#pragma unroll
      for (int i = 0; i < 4; i++) x[2 * i] = __uint_as_float(w[i] << 16), x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) a = fmaxf(a, fabsf(x[i]));
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      uint32_t bits = __float_as_uint(__fdiv_rn(fmaxf(a, 1e-4f), 448.f));
      if (bits & 0x007FFFFFu) bits = (bits + 0x00800000u) & 0x7F800000u;
      const float s = __uint_as_float(bits), si = __fdiv_rn(1.f, s);
      if ((lane & 15) == 0) S.qs[h][d0 >> 7] = s;
      *reinterpret_cast<uint2*>(&S.q[h][d0]) =
          make_uint2(e4m3x4(__fmul_rn(x[0], si), __fmul_rn(x[1], si), __fmul_rn(x[2], si), __fmul_rn(x[3], si)),
                     e4m3x4(__fmul_rn(x[4], si), __fmul_rn(x[5], si), __fmul_rn(x[6], si), __fmul_rn(x[7], si)));
    }
  }
  {  // valid entries a chunk (cs[c] = before chunk c); the rows themselves are looked up chunk by chunk (group 1)
    constexpr int kR = (kMlaLd + 255) / 256;
    int ok[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int i = k * 256 + tid;
      const int tp = i < nv ? __ldg(lr + i) : -1;
      ok[k] = tp >= 0 && (P.c.split == 1 || ((tp >> 8) & 1) == P.c.rank);
    }
    int base = 0;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * 256;
      if (bb >= ld) break;
      const int i = bb + tid;
      const unsigned bal = __ballot_sync(0xffffffffu, ok[k]);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (i < ld && i % kMlaChunk == 0) S.cs[i / kMlaChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) {
      S.cs[nch] = base;
      mb_init(&S.full[0], 128), mb_init(&S.full[1], 128);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
  }
  const int total = S.cs[nch];
  auto start = [&](int j) {
    if (j == 0) return 0;
    if (j >= G) return nch;
    const int k = (j * total + G - 1) / G;
    int c = 0;
    while (c < nch && S.cs[c] < k) c++;
    return c;
  };
  const int cb = start(pc), ce = start(pc + 1);
  if (pc > 0 && tid < 32)
    for (int c = cb; c < ce; c++)
      if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (tid >> 4) * kSlab + 16 * kMlaLat + (tid & 15)] = -INFINITY;
  auto next_chunk = [&](int c) {  // the first non-empty chunk ≥ c (ce: none)
    while (c < ce && S.cs[c] == S.cs[c + 1]) c++;
    return c;
  };

  // group 1: the chunk compaction (code of entry 128c + gt requested one chunk ahead) and the tile issue
  int pre_c = -1, pre_code = -1;
  auto prefetch = [&](int c) {
    pre_c = c, pre_code = -1;
    if (c < ce) {
      const int i = c * kMlaChunk + gt;
      const int tp = i < nv ? __ldg(lr + i) : -1;
      pre_code = tp < 0 ? -1 : cache_row(P.c, slot, tp);
    }
  };
  auto compact = [&](int c) {  // S.ck ← chunk c's rows in list order (c == pre_c); then prefetch the next chunk
    const int code = pre_code;
    const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
    bar_sync(4, 128);  // the previous chunk's S.ck reads done
    if (lane == 0) S.wcnt[warp] = __popc(bal);
    bar_sync(4, 128);
    int pre = __popc(bal & ((1u << lane) - 1));
#pragma unroll
    for (int w = 4; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0;
    if (code >= 0) S.ck[pre] = code;
    bar_sync(4, 128);
    prefetch(next_chunk(c + 1));
  };
  auto issue = [&](int o, int n, int buf) {  // tile rows ck[o … o + n) (rows ≥ n zero-filled), 33 × 16 B a row
    for (int i = gt; i < QT * (RS / 16); i += 128) {
      const int kk = i / (RS / 16), p = i - kk * (RS / 16);
      const bool okk = kk < n;
      const uint8_t* src = okk ? kvb + (size_t)S.ck[o + kk] * RS + 16 * p : kvb;
      cp_async16(&S.k[buf][kk][16 * p], src, okk);
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sm(&S.full[buf])) : "memory");
  };
  int cc = next_chunk(cb), off = 0;
  if (grp == 1 && cc < ce) {
    prefetch(cc);
    compact(cc);
    issue(0, min(QT, S.cs[cc + 1] - S.cs[cc]), 0);
  }
  __syncthreads();  // Q in shared memory

  float o[16][4], ac[16][4];  // P·V: V chunk wg (dims 128·wg + 8j + 2t, +1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;  // softmax: head sh, keys sl + 8i
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;
  if (cc < ce && grp == 1) bar_arrive(1, 256);  // G0 starts

  for (int ti = 0; cc < ce; ti++) {
    const int buf = ti & 1, cn = S.cs[cc + 1] - S.cs[cc], n = min(QT, cn - off);
    const bool lastt = off + QT >= cn;
    int ncc = cc, noff = off + QT;
    if (lastt) ncc = next_chunk(cc + 1), noff = 0;
    if (grp == 1 && ncc < ce) {
      if (ti > 0) bar_sync(bg, 128);  // the group's P·V of tile ti − 1 done (G0's came before it)
      if (noff == 0) compact(ncc);
      issue(noff, min(QT, S.cs[ncc + 1] - S.cs[ncc] - noff), buf ^ 1);
    }
    bar_sync(bt, 256);  // my turn (QK)
    mb_wait(&S.full[buf], (ti >> 1) & 1);
    const uint8_t* kt = &S.k[buf][0][0];
    if (16 * wg < n) {  // scores of keys 16·wg … (m16) × the group's 16 heads (2 n8), per 128-dim tile b
      float acc[4][2][4];
#pragma unroll
      for (int b = 0; b < 4; b++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++) acc[b][nt][0] = acc[b][nt][1] = acc[b][nt][2] = acc[b][nt][3] = 0.f;
      const uint8_t* ka = kt + (16 * wg + (lane & 15)) * RS + (lane >> 4) * 16;
#pragma unroll
      for (int b = 0; b < 4; b++)
#pragma unroll
        for (int kp = 0; kp < 2; kp++) {
          uint32_t bq[2][4];
#pragma unroll
          for (int nt = 0; nt < 2; nt++)
            ldsm_x4(bq[nt][0], bq[nt][1], bq[nt][2], bq[nt][3], &S.q[32 * 0 + hb + 8 * nt + (lane & 7)][128 * b + 64 * kp + (lane >> 3) * 16]);
#pragma unroll
          for (int k2 = 0; k2 < 2; k2++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, ka + 128 * b + 64 * kp + 32 * k2);
#pragma unroll
            for (int nt = 0; nt < 2; nt++) mma_fp8(acc[b][nt], a0, a1, a2, a3, bq[nt][2 * k2], bq[nt][2 * k2 + 1]);
          }
        }
      // qk = (((0 + acc0·sq0·sk0) + acc1·sq1·sk1) + …) · C; rows: keys g | g + 8, cols: heads 2t, 2t + 1
      const int key0 = 16 * wg + g;
      float sk[2][4];
#pragma unroll
      for (int b = 0; b < 4; b++)
        sk[0][b] = *reinterpret_cast<const float*>(kt + key0 * RS + kMlaLat + 4 * b),
        sk[1][b] = *reinterpret_cast<const float*>(kt + (key0 + 8) * RS + kMlaLat + 4 * b);
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int h = 8 * nt + 2 * t + (e & 1), kr = e >> 1;
          float qk = 0.f;
#pragma unroll
          for (int b = 0; b < 4; b++) qk = __fadd_rn(qk, __fmul_rn(acc[b][nt][e], __fmul_rn(S.qs[hb + h][b], sk[kr][b])));
          S.w[grp][h][key0 + 8 * kr] = __fmul_rn(qk, kC);
        }
    }
    bar_arrive(bo, 256);
    bar_sync(bg, 128);
    {  // online softmax of head sh over the tile's keys sl + 8i; the P scales per V chunk
      float w[8];
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int j = sl + 8 * i;
        w[i] = j < n ? S.w[grp][sh][j] : -INFINITY;
        mx = fmaxf(mx, w[i]);
      }
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
      const float mn = fmaxf(m, mx);
#pragma unroll
      for (int i = 0; i < 8; i++) w[i] = ex2(__fsub_rn(w[i], mn));  // padding: 2^−inf = 0
      const float fac = ex2(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(__fadd_rn(w[0], w[1]), __fadd_rn(w[2], w[3])),
                            __fadd_rn(__fadd_rn(w[4], w[5]), __fadd_rn(w[6], w[7])));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, x));
      l = __fadd_rn(__fmul_rn(l, fac), sum);
      m = mn;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++)
          v = fmaxf(v, __fmul_rn(w[i], *reinterpret_cast<const float*>(kt + (sl + 8 * i) * RS + kMlaLat + 4 * c)));
#pragma unroll
        for (int x = 4; x > 0; x >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, x));
        if (sl == 0) S.sc[grp][c][sh] = __fdiv_rn(fmaxf(v, 1e-10f), 448.f);
      }
#pragma unroll
      for (int i = 0; i < 8; i++) S.w[grp][sh][sl + 8 * i] = w[i];
      if (sl == 0) S.f[grp][sh] = fac;
      if (lastt) {
        if (pc == 0) {
          const Fold fd = fold_ml(am, al, m, l);
          if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        } else if (sl == 0) {
          float* wp = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
          wp[16 * kMlaLat + sh] = m, wp[16 * kMlaLat + 16 + sh] = l;
        }
        m = -INFINITY, l = 0.f;
      }
    }
    bar_sync(bg, 128);  // the group's w and P scales complete
    // P fragments of V chunk c = wg, both limbs: heads g | g + 8, keys 32ks + 4t … (+16)
    const int c = wg, nks = n > 32 ? 2 : 1;
    uint32_t ph[2][4], pl[2][4];
    {
      const float si0 = __fdiv_rn(1.f, S.sc[grp][c][g]), si1 = __fdiv_rn(1.f, S.sc[grp][c][g + 8]);
#pragma unroll
      for (int ks = 0; ks < 2; ks++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {  // hf: keys +0 | +16
          const int kb = 32 * ks + 16 * hf + 4 * t;
          float vs[4];
#pragma unroll
          for (int i = 0; i < 4; i++) vs[i] = *reinterpret_cast<const float*>(kt + (kb + i) * RS + kMlaLat + 4 * c);
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {  // head g | g + 8 → a0 / a1 (keys +0), a2 / a3 (keys +16)
            const float4 wv = *reinterpret_cast<const float4*>(&S.w[grp][g + 8 * hh][kb]);
            const float si = hh ? si1 : si0;
            const float4 x = make_float4(__fmul_rn(__fmul_rn(wv.x, vs[0]), si), __fmul_rn(__fmul_rn(wv.y, vs[1]), si),
                                         __fmul_rn(__fmul_rn(wv.z, vs[2]), si), __fmul_rn(__fmul_rn(wv.w, vs[3]), si));
            p_limbs(x, ph[ks][2 * hf + hh], pl[ks][2 * hf + hh]);
          }
        }
    }
    const float sc0 = S.sc[grp][c][g], sc1 = S.sc[grp][c][g + 8];
    bar_sync(bt, 256);  // my turn again (P·V)
    {
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
#pragma unroll
      for (int jh = 0; jh < 2; jh++) {
        float xv[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) xv[j][0] = xv[j][1] = xv[j][2] = xv[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
          if (ks >= nks) break;  // keys 32…63 all padding (w = 0)
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint32_t b0, b1;
            v_frag(b0, b1, kt, 32 * ks, 128 * c + 8 * (8 * jh + j) + g, t);
            mma_fp8(xv[j], ph[ks][0], ph[ks][1], ph[ks][2], ph[ks][3], b0, b1);
            mma_fp8(xv[j], pl[ks][0], pl[ks][1], pl[ks][2], pl[ks][3], b0, b1);
          }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          float* oj = o[8 * jh + j];
          oj[0] = __fadd_rn(oj[0], __fmul_rn(xv[j][0], sc0)), oj[1] = __fadd_rn(oj[1], __fmul_rn(xv[j][1], sc0));
          oj[2] = __fadd_rn(oj[2], __fmul_rn(xv[j][2], sc1)), oj[3] = __fadd_rn(oj[3], __fmul_rn(xv[j][3], sc1));
        }
      }
    }
    if (!(grp == 1 && ncc >= ce)) bar_arrive(bo, 256);
    if (lastt) {
      if (pc == 0) {
        const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]};
        const Fold f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
        for (int j = 0; j < 16; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        }
      } else {
        float* wp = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int d = 128 * c + 8 * j + 2 * t;
          __stcg(reinterpret_cast<float2*>(wp + g * kMlaLat + d), make_float2(o[j][0], o[j][1]));
          __stcg(reinterpret_cast<float2*>(wp + (g + 8) * kMlaLat + d), make_float2(o[j][2], o[j][3]));
        }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    }
    cc = ncc, off = noff;
  }
  if (pc > 0) return;
  const int hp = 32 * pr + hb;  // the group's first head of q_lat
  if (G == 1) {
    bar_sync(bg, 128);
    if (sl == 0) {
      S.fa[grp][sh] = al, S.fm[grp][sh] = am == -INFINITY;
      store_lse(P, r, hp + sh, am, al);
    }
    bar_sync(bg, 128);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int d = 128 * wg + 8 * j + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        const float lh = S.fa[grp][h];
        const bool none = S.fm[grp][h];
        store2(P, r, hp + h, d, none ? 0.f : __fdiv_rn(ac[j][2 * hf], lh), none ? 0.f : __fdiv_rn(ac[j][2 * hf + 1], lh));
      }
    }
    return;
  }
  float* w0 = wrow + grp * kSlab;
  if (sl == 0) w0[16 * kMlaLat + sh] = am, w0[16 * kMlaLat + 16 + sh] = al;
  if (tid == 0) reinterpret_cast<int*>(wrow)[2 * kSlab] = ce;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    __stcg(reinterpret_cast<float2*>(w0 + g * kMlaLat + d), make_float2(ac[j][0], ac[j][1]));
    __stcg(reinterpret_cast<float2*>(w0 + (g + 8) * kMlaLat + d), make_float2(ac[j][2], ac[j][3]));
  }
}
}  // namespace q8

#include "kernels/mla/p631_q8pf.cuh"

// the merge of one (row, head): grid M · 32, 128 threads × 4 dims (mla.h)
template <bool BF>
__global__ void __launch_bounds__(128) k_merge(const void* __restrict__ p0, const float* __restrict__ l0,
                                               const void* __restrict__ p1, const float* __restrict__ l1, long ldp,
                                               long ldl, bf16* o_lat, float* o32) {
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, h = blockIdx.x % 32, r = blockIdx.x / 32;
  const float L0 = __ldg(l0 + (size_t)r * ldl + h), L1 = __ldg(l1 + (size_t)r * ldl + h);
  const size_t i = (size_t)r * ldp + (size_t)h * kMlaLat + 4 * tid;
  float a[4], b[4];
  if (BF) {
    const uint2 x = __ldg(reinterpret_cast<const uint2*>(static_cast<const bf16*>(p0) + i));
    const uint2 y = __ldg(reinterpret_cast<const uint2*>(static_cast<const bf16*>(p1) + i));
    a[0] = __uint_as_float(x.x << 16), a[1] = __uint_as_float(x.x & 0xFFFF0000u);
    a[2] = __uint_as_float(x.y << 16), a[3] = __uint_as_float(x.y & 0xFFFF0000u);
    b[0] = __uint_as_float(y.x << 16), b[1] = __uint_as_float(y.x & 0xFFFF0000u);
    b[2] = __uint_as_float(y.y << 16), b[3] = __uint_as_float(y.y & 0xFFFF0000u);
  } else {
    const float4 x = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p0) + i));
    const float4 y = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p1) + i));
    a[0] = x.x, a[1] = x.y, a[2] = x.z, a[3] = x.w, b[0] = y.x, b[1] = y.y, b[2] = y.z, b[3] = y.w;
  }
  const float L = fmaxf(L0, L1);
  float w0 = 0.f, w1 = 0.f;
  if (L != -INFINITY) w0 = ex2(__fsub_rn(L0, L)), w1 = ex2(__fsub_rn(L1, L));
  const float den = __fadd_rn(w0, w1);
  float x[4];
#pragma unroll
  for (int k = 0; k < 4; k++)
    x[k] = L == -INFINITY ? 0.f : __fdiv_rn(__fadd_rn(__fmul_rn(a[k], w0), __fmul_rn(b[k], w1)), den);
  const size_t j = ((size_t)r * kMlaHeads + h) * kMlaLat + 4 * tid;
  if (o_lat) *reinterpret_cast<uint2*>(o_lat + j) = make_uint2(pack2(x[0], x[1]), pack2(x[2], x[3]));
  if (o32) *reinterpret_cast<float4*>(o32 + j) = make_float4(x[0], x[1], x[2], x[3]);
}

// the merge in V space of one (row, head): grid M · 32, 64 threads × 4 dims (mla.h mla_merge_v) — k_merge's
// arithmetic on 256-wide rows. q (P628): the bf16 results also (o null: only) as o_proj's FP8-block activation — a
// 128-dim group = one warp (gk::act_q8_group, gemm_act_quant's bytes)
__global__ void __launch_bounds__(64) k_merge_v(const bf16* __restrict__ p0, const float* __restrict__ l0,
                                                const bf16* __restrict__ p1, const float* __restrict__ l1, long ldp0,
                                                long ldp1, long ldl, bf16* __restrict__ o, long ldo,
                                                uint8_t* __restrict__ q, float* __restrict__ qs, long ldq, long ldqs) {
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, h = blockIdx.x % 32, r = blockIdx.x / 32;
  const float L0 = __ldg(l0 + (size_t)r * ldl + h), L1 = __ldg(l1 + (size_t)r * ldl + h);
  const size_t i = (size_t)h * kMlaV + 4 * tid;
  const uint2 x = __ldg(reinterpret_cast<const uint2*>(p0 + (size_t)r * ldp0 + i)),
              y = __ldg(reinterpret_cast<const uint2*>(p1 + (size_t)r * ldp1 + i));
  const float a[4] = {__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xFFFF0000u), __uint_as_float(x.y << 16),
                      __uint_as_float(x.y & 0xFFFF0000u)};
  const float b[4] = {__uint_as_float(y.x << 16), __uint_as_float(y.x & 0xFFFF0000u), __uint_as_float(y.y << 16),
                      __uint_as_float(y.y & 0xFFFF0000u)};
  const float L = fmaxf(L0, L1);
  float w0 = 0.f, w1 = 0.f;
  if (L != -INFINITY) w0 = ex2(__fsub_rn(L0, L)), w1 = ex2(__fsub_rn(L1, L));
  const float den = __fadd_rn(w0, w1);
  float z[4];
#pragma unroll
  for (int k = 0; k < 4; k++)
    z[k] = L == -INFINITY ? 0.f : __fdiv_rn(__fadd_rn(__fmul_rn(a[k], w0), __fmul_rn(b[k], w1)), den);
  const uint32_t z01 = pack2(z[0], z[1]), z23 = pack2(z[2], z[3]);
  if (o) *reinterpret_cast<uint2*>(o + (size_t)r * ldo + (size_t)h * kMlaV + 4 * tid) = make_uint2(z01, z23);
  if (q) {
    const float v[4] = {__uint_as_float(z01 << 16), __uint_as_float(z01 & 0xFFFF0000u), __uint_as_float(z23 << 16),
                        __uint_as_float(z23 & 0xFFFF0000u)};
    gk::act_q8_group<4>(v, q + (size_t)r * ldq + (size_t)h * kMlaV + 4 * tid, qs + (size_t)r * ldqs + 2 * h + (tid >> 5));
  }
}

// the cache store: grid M, 64 threads. bf16: 16 B a thread. FP8: upstream's concat_and_cache_ds_mla NoPE part —
// thread i: dims 8i … 8i + 7; half-warp = a 128-dim tile: amax (xor 8, 4, 2, 1 in the half-warp), s = max(amax / 448,
// 1e-4) → 2^⌈log2 s⌉ (exp2f / ceilf / log2f as upstream), stored by lanes 0 / 16; codes = cvt satfinite (x / s).
template <bool FP8>
__global__ void __launch_bounds__(64) k_kv_store(const bf16* __restrict__ kvn, long ldk, const int* __restrict__ slot,
                                                 const int* __restrict__ pos, MlaCache c) {
  pdl_launch();
  pdl_wait();
  const int m = blockIdx.x, i = threadIdx.x;
  const int row = cache_row(c, __ldg(slot + m), __ldg(pos + m));
  if (row < 0) return;  // another rank's token
  const uint4 u = reinterpret_cast<const uint4*>(kvn + (size_t)m * ldk)[i];
  if (!FP8) {
    reinterpret_cast<uint4*>(static_cast<uint8_t*>(c.kv) + (size_t)row * kMlaRowBf16)[i] = u;
    return;
  }
  uint8_t* dst = static_cast<uint8_t*>(c.kv) + (size_t)row * kMlaRowFp8;
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  float v[8];
#pragma unroll
  for (int k = 0; k < 4; k++) v[2 * k] = __uint_as_float(w[k] << 16), v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
  float a = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                  fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
  for (int off = 8; off > 0; off /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off, 16));
  float sc = fmaxf(a / 448.f, 1e-4f);
  sc = exp2f(ceilf(log2f(sc)));
  const int lane = i & 31;
  if (lane == 0 || lane == 16) reinterpret_cast<float*>(dst + kMlaLat)[(i >> 5) * 2 + (lane >> 4)] = sc;
  uint32_t q[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < 8; k++)
    q[k >> 2] |= uint32_t(__nv_cvt_float_to_fp8(v[k] / sc, __NV_SATFINITE, __NV_E4M3)) << (8 * (k & 3));
  *reinterpret_cast<uint2*>(dst + 8 * i) = make_uint2(q[0], q[1]);
}

// ---- host helpers ----------------------------------------------------------------------------------------------
// Default (11-30): on an fp8 cache, Q and P stay bf16 (the exact-dequant bf16 MMA path) — today it is both faster
// (prefill 4096 @128K 13.3 vs 23.7 ms) and closer to fp32 than upstream's FP8 Q / P. G53_MLA_QP_FP8=1 runs upstream's
// FlashInfer SM120 FP8 Q / P form (q8::k_q8); a stage-4 item: make it faster than bf16 (floor 4.6 ms), then flip.
// (read at every call)
// Default since 11-30 session 2: prefill chunks use upstream's FP8 Q / P (P631: 9.99 vs 12.83 ms bf16 at 4096 @128K),
// decode / verify keep bf16 Q / P (FP8 slower there: M 24 .158 vs .111 ms). G53_MLA_QP_FP8=1: FP8 in both kinds;
// =0: bf16 Q / P in both kinds; =pf: the default.
bool qp_bf16(MlaKind kind) {
  const char* e = std::getenv("G53_MLA_QP_FP8");
  if (e && e[0] == '1') return false;
  if (e && e[0] == '0') return true;
  return kind != kMlaPrefill;
}

int sm_count() {
  static int v = 0;
  if (!v) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
  }
  return v;
}

template <typename K>
void set_smem(K* k, size_t bytes) {
  CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
}

template <typename... P, typename... A>
void launch(void (*k)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{grid, block, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<P>(args)...));
}

template <int K, int NB, bool TRANS, int XB>
void run_bmm_dec(const bf16* x, long xm, const bf16* kvb, int H, int M, bf16* y, long ym, cudaStream_t s) {
  constexpr int N = TRANS ? kMlaLat : kMlaV;
  constexpr size_t smem = sizeof(BmmDecSmem<K, NB, TRANS, XB>);
  static bool attr = false;
  if (!attr) set_smem(k_bmm_dec<K, NB, TRANS, XB>, smem), attr = true;
  launch(k_bmm_dec<K, NB, TRANS, XB>, dim3(H * N / NB, 1), dim3(128), smem, s, x, xm, kvb, M, M, y, ym);
}

template <bool TRANS>
void run_bmm_pf(const bf16* x, long xm, const bf16* kvb, int H, int M, bf16* y, long ym, cudaStream_t s) {
  constexpr int N = TRANS ? kMlaLat : kMlaV;
  constexpr size_t smem = sizeof(BmmPfSmem<TRANS>);
  static bool attr = false;
  if (!attr) set_smem(k_bmm_pf<TRANS>, smem), attr = true;
  static_assert(kMlaHeads % kPfHG == 0, "head groups");
  launch(k_bmm_pf<TRANS>, dim3(H * (N / 64) * cdiv(M, 64)), dim3(128), smem, s, x, xm, kvb, M, y, ym);
}

}  // namespace

void mla_absorb(const bf16* q, long ldq, const bf16* kvb, int H, int M, bf16* q_lat, MlaKind kind, cudaStream_t s) {
  (void)kind;  // the same bits in both kinds: M picks the kernel
  if (M <= 0) return;
  if (ldq % 8 || (H != kMlaHeads && H != kMlaAllHeads)) qlog::fail("mla", "absorb: ldq %ld, %d heads", ldq, H);
  const long ym = (long)H * kMlaLat;
  if (M <= 16) run_bmm_dec<kMlaNope, 64, true, 1>(q, ldq, kvb, H, M, q_lat, ym, s);
  else if (M <= kMlaMaxDecRows) run_bmm_dec<kMlaNope, 64, true, 2>(q, ldq, kvb, H, M, q_lat, ym, s);
  else run_bmm_pf<true>(q, ldq, kvb, H, M, q_lat, ym, s);
}

void mla_vup(const bf16* o_lat, const bf16* kvb, int M, bf16* o, long ldo, MlaKind kind, cudaStream_t s) {
  (void)kind;
  if (M <= 0) return;
  if (ldo % 8 || ldo < (long)kMlaHeads * kMlaV) qlog::fail("mla", "vup: ldo %ld", ldo);
  const long xm = (long)kMlaHeads * kMlaLat;
  if (M <= 16) run_bmm_dec<kMlaLat, 16, false, 1>(o_lat, xm, kvb, kMlaHeads, M, o, ldo, s);
  else if (M <= kMlaMaxDecRows) run_bmm_dec<kMlaLat, 16, false, 2>(o_lat, xm, kvb, kMlaHeads, M, o, ldo, s);
  else run_bmm_pf<false>(o_lat, xm, kvb, kMlaHeads, M, o, ldo, s);
}

void mla_vup_heads(const bf16* x, int H, const bf16* kvb, int M, bf16* o, long ldo, MlaKind kind, cudaStream_t s) {
  (void)kind;
  if (M <= 0) return;
  if (H != kMlaHeads && H != kMlaAllHeads) qlog::fail("mla", "vup_heads: %d heads", H);
  if (ldo % 8 || ldo < (long)H * kMlaV) qlog::fail("mla", "vup_heads: ldo %ld", ldo);
  const long xm = (long)H * kMlaLat;
  if (M <= 16) run_bmm_dec<kMlaLat, 16, false, 1>(x, xm, kvb, H, M, o, ldo, s);
  else if (M <= kMlaMaxDecRows) run_bmm_dec<kMlaLat, 16, false, 2>(x, xm, kvb, H, M, o, ldo, s);
  else run_bmm_pf<false>(x, xm, kvb, H, M, o, ldo, s);
}

void mla_merge_v(const bf16* p0, const float* l0, const bf16* p1, const float* l1, long ldp0, long ldp1, long ldl,
                 int M, bf16* o, long ldo, cudaStream_t s, uint8_t* q, float* qs, long ldq, long ldqs) {
  if (M <= 0) return;
  const long w = (long)kMlaHeads * kMlaV;
  if (ldp0 % 4 || ldp0 < w || ldp1 % 4 || ldp1 < w || ldl < kMlaHeads || (o && (ldo % 4 || ldo < w)) || (!o && !q))
    qlog::fail("mla", "merge_v: strides %ld %ld %ld %ld", ldp0, ldp1, ldl, ldo);
  if (q && (ldq % 16 || ldq < w || !qs || ldqs < w / 128))
    qlog::fail("mla", "merge_v: quantized output ldq %ld, ldqs %ld", ldq, ldqs);
  launch(k_merge_v, dim3(M * kMlaHeads), dim3(64), 0, s, p0, l0, p1, l1, ldp0, ldp1, ldl, o, ldo, q, qs, ldq, ldqs);
}

size_t mla_ws_bytes() { return (size_t)kPieceRows * (kMaxCh + 1) * kSlot * sizeof(float); }

void mla_attn(const bf16* q_lat, int H, const int* list, int ld, const int* cnt, const int* slot, int M, MlaCache c,
              MlaOut out, void* ws, MlaKind kind, cudaStream_t s) {
  if (M <= 0) return;
  if (ld <= 0 || ld > kMlaLd) qlog::fail("mla", "attn: list row %d", ld);
  if (H != kMlaHeads && H != kMlaAllHeads) qlog::fail("mla", "attn: %d heads", H);
  if (c.split != 1 && c.split != 2) qlog::fail("mla", "attn: split %d", c.split);
  if (c.split == 2 && (!out.part || !out.lse)) qlog::fail("mla", "attn: the position split gives partials + lse");
  if (c.table && c.page_shift > (c.split == 2 ? 8 : 30)) qlog::fail("mla", "attn: pages of 2^%d tokens", c.page_shift);
  AttnP P;
  P.q = q_lat, P.H = H, P.npr = H / 32, P.list = list, P.cnt = cnt, P.ld = ld, P.nch = cdiv(ld, kMlaChunk);
  P.slot = slot, P.c = c, P.o = out.o, P.o32 = out.o32, P.part = out.part, P.part_bf16 = out.part_bf16;
  P.lse = out.lse, P.M = M, P.ws = static_cast<float*>(ws);
  if (c.fp8 && !qp_bf16(kind) && kind == kMlaPrefill) {  // FP8 Q and P, the prefill rule (p631_q8pf.cuh)
    constexpr size_t smem = sizeof(p631::Smem);
    static bool attr = false;
    if (!attr) {
      set_smem(p631::k_pf<false, false>, smem), set_smem(p631::k_pf<true, false>, smem);
      set_smem(p631::k_pf<true, true>, smem), attr = true;
    }
    P.G = 1;
    const bool cpa = patch::on(patch::mla_pf8_cpa), trim = cpa && patch::on(patch::mla_pf8_trim);
    launch(trim ? p631::k_pf<true, true> : cpa ? p631::k_pf<true, false> : p631::k_pf<false, false>,
           dim3(std::min(M * P.npr, sm_count())), dim3(p631::kTh), smem, s, P);
    return;
  }
  if (c.fp8 && !qp_bf16(kind)) {  // FP8 Q and P (upstream's math), kDec
    constexpr size_t smem = sizeof(q8::Smem);
    static bool attr = false;
    if (!attr) set_smem(q8::k_q8, smem), attr = true;
    if (kind != kMlaPrefill && M > kMlaMaxDecRows) qlog::fail("mla", "attn: %d decode rows > %d", M, kMlaMaxDecRows);
    const int rs = M * P.npr;
    P.G = kind == kMlaPrefill || rs > kPieceRows ? 1 : std::max(1, std::min(P.nch, sm_count() / rs));
    if (P.G > 1 && !ws) qlog::fail("mla", "attn: no workspace");
    launch(q8::k_q8, dim3(rs * P.G), dim3(256), smem, s, P);
    if (P.G > 1) launch(k_dec_fold, dim3(rs * 32), dim3(128), 0, s, P);
    return;
  }
  if (kind == kMlaPrefill && c.fp8 && patch::on(patch::mla_pf_ws)) {  // P630: the same bits, P210's schedule
    constexpr size_t smem = sizeof(p630::Smem);
    static bool attr = false;
    if (!attr) set_smem(p630::k_pf, smem), attr = true;
    P.G = 1;
    launch(p630::k_pf, dim3(std::min(M * P.npr, sm_count())), dim3(p630::kTh), smem, s, P);
    return;
  }
  if (kind == kMlaPrefill) {
    constexpr size_t smem = sizeof(pf::Smem);
    static bool attr = false;
    if (!attr) set_smem(pf::k_pf<false>, smem), set_smem(pf::k_pf<true>, smem), attr = true;
    P.G = 1;
    if (c.fp8) launch(pf::k_pf<true>, dim3(M * P.npr), dim3(pf::threads<true>()), smem, s, P);
    else launch(pf::k_pf<false>, dim3(M * P.npr), dim3(pf::threads<false>()), smem, s, P);
    return;
  }
  if (M > kMlaMaxDecRows) qlog::fail("mla", "attn: %d decode rows > %d", M, kMlaMaxDecRows);
  // pieces a (row, head pair): one wave of CTAs (one an SM) up to 23 of them, ≤ the chunks; 1 above (HY4 P561's rule)
  const int rs = M * P.npr;
  P.G = rs > kPieceRows ? 1 : std::max(1, std::min(P.nch, sm_count() / rs));
  if (P.G > 1 && !ws) qlog::fail("mla", "attn: no workspace");
  if (c.fp8 && patch::on(patch::mla_dec_ws)) {  // P633: the same bits, free-running groups + a producer warpgroup
    constexpr size_t smem = sizeof(p633::Smem);
    static bool attr = false;
    if (!attr) set_smem(p633::k_dec, smem), attr = true;
    launch(p633::k_dec, dim3(rs * P.G), dim3(p633::kTh), smem, s, P);
    if (P.G > 1) launch(k_dec_fold, dim3(rs * 32), dim3(128), 0, s, P);
    return;
  }
  constexpr size_t smem = sizeof(DecSmem);
  static bool attr = false;
  if (!attr) set_smem(k_dec<false>, smem), set_smem(k_dec<true>, smem), attr = true;
  if (c.fp8) launch(k_dec<true>, dim3(rs * P.G), dim3(256), smem, s, P);
  else launch(k_dec<false>, dim3(rs * P.G), dim3(256), smem, s, P);
  if (P.G > 1) launch(k_dec_fold, dim3(rs * 32), dim3(128), 0, s, P);
}

void mla_merge(const void* p0, const float* l0, const void* p1, const float* l1, long ldp, long ldl, bool part_bf16,
               int M, bf16* o_lat, float* o32, cudaStream_t s) {
  if (M <= 0) return;
  if (ldp % 8 || ldp < (long)kMlaHeads * kMlaLat || ldl < kMlaHeads)
    qlog::fail("mla", "merge: strides %ld %ld", ldp, ldl);
  if (part_bf16) launch(k_merge<true>, dim3(M * kMlaHeads), dim3(128), 0, s, p0, l0, p1, l1, ldp, ldl, o_lat, o32);
  else launch(k_merge<false>, dim3(M * kMlaHeads), dim3(128), 0, s, p0, l0, p1, l1, ldp, ldl, o_lat, o32);
}

void mla_kv_store(const bf16* kvn, long ldk, const int* slot, const int* pos, int M, MlaCache c, cudaStream_t s) {
  if (M <= 0) return;
  if (ldk % 8) qlog::fail("mla", "kv_store: ldk %ld", ldk);
  if (c.fp8) launch(k_kv_store<true>, dim3(M), dim3(64), 0, s, kvn, ldk, slot, pos, c);
  else launch(k_kv_store<false>, dim3(M), dim3(64), 0, s, kvn, ldk, slot, pos, c);
}

}  // namespace glm53f
