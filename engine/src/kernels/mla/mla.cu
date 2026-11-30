// mla.cu — the sparse MLA core (contract and bits: mla.h). Schedules ported from HY4's attn_core final forms (P280
// two head groups, P290 / P561 decode pieces + PDL fold, P520 prefill producer warp + 16-key tiles) and ERNIE's dsa_bmm
// (P048 decode slab loads, P093 prefill tiles), generalised to GLM's shapes (32 heads a rank, latent 512, NoPE, list
// 2051, no sink).
#include "kernels/mla/mla.h"

#include <algorithm>

#include "core/log.h"
#include "kernels/mla/mla_dev.cuh"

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

// kDec / small M: grid (32 · N / NB, row blocks of rb rows), 128 threads. The CTA's whole k slab (K × NB) in shared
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

// prefill (large M): grid (32 · N / 64, ⌈M / 64⌉), 128 threads; CTA tile 64 rows × 64 cols, warp (wm, wn) 32 × 32
// (2 m16 × 4 n8), k in stages of 32 through a 3-stage cp.async ring. The same per-element chain as k_bmm_dec.
constexpr int kPfBK = 32, kPfST = 3;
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
  const int h = blockIdx.x / NBK, n0 = (blockIdx.x % NBK) * 64, m0 = blockIdx.y * 64;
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
// Attention, kDec: grid (row, piece) row-major, 256 threads = two groups of 4 warps (heads 0–15 | 16–31) taking turns
// on the tensor cores. Piece pc of a row: chunks [cb, ce); piece 0 folds as it goes, the others store chunk partials.
// ================================================================================================================
constexpr int kKT = 32;                                  // keys a tile
constexpr int kRS = kMlaLat + 8;                         // smem key row stride (bf16): conflict-free ldmatrix
constexpr int kMaxCh = (kMlaLd + kMlaChunk - 1) / kMlaChunk;  // 17 (as for 2051 entries)
constexpr int kListPad = (kMlaList + 7) / 8 * 8;  // compacted keys (≤ kMlaList valid entries a row)
constexpr int kSlab = 16 * kMlaLat + 32;                 // a 16-head group's partial: o [16][512], m [16], l [16]
constexpr int kSlot = 2 * kSlab + 4;                     // a (row, chunk) slot: both groups + header
constexpr int kPieceRows = 23;                           // rows that may be cut into pieces (workspace)
constexpr float kC = float(1.4426950408889634 * 0.0625);  // log2 e / 16 (scale · log2 e, one fp32)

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
  const int* list;
  const int* cnt;
  int ld, nch;
  const int* slot;
  MlaCache c;
  bf16* o;
  float* o32;
  int M, G;
  float* ws;
};

__device__ __forceinline__ int cache_row(const MlaCache& c, int slot, int t) {
  if (c.table) {
    const int pg = __ldg(c.table + (size_t)slot * c.ld_table + (t >> c.page_shift));
    return (pg << c.page_shift) | (t & ((1 << c.page_shift) - 1));
  }
  return int((long)slot * c.slot_rows + t);
}

__device__ __forceinline__ void emit_final(const AttnP& P, int r, int h, int d, float v0, float v1, float l, bool none) {
  const float x0 = none ? 0.f : __fdiv_rn(v0, l), x1 = none ? 0.f : __fdiv_rn(v1, l);
  const size_t i = ((size_t)r * kMlaHeads + h) * kMlaLat + d;
  if (P.o) *reinterpret_cast<uint32_t*>(P.o + i) = pack2(x0, x1);
  if (P.o32) *reinterpret_cast<float2*>(P.o32 + i) = make_float2(x0, x1);
}

__global__ void __launch_bounds__(256, 1) k_dec(AttnP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  DecSmem& S = *reinterpret_cast<DecSmem*>(smraw);
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int G = P.G, pc = blockIdx.x % G, r = blockIdx.x / G, nch = P.nch;
  const int slot = __ldg(P.slot + r);
  const int hb = 16 * grp;  // the group's first head
  float* const wrow = P.ws + (size_t)r * (nch + 1) * kSlot;

  const int nt = wg >> 1, kh = wg & 1;  // QK: heads 8nt … of the group, dims 256kh …
  uint32_t qb[16][2];
  {
    const bf16* qr = P.q + ((size_t)r * kMlaHeads + hb + 8 * nt + g) * kMlaLat + 256 * kh + 2 * t;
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
  auto issue = [&](int o, int n, int buf) {  // group 1: 32 key rows × 64 pieces of 16 B, rows ≥ n zero-filled
    const int p0 = (gt & 7) * 8;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int kk = (gt >> 3) + 16 * hh;
      const bool ok = kk < n;
      const bf16* src = ok ? P.c.kv + (size_t)S.key[o + kk] * kMlaLat + p0 : P.q;
      bf16* dst = &S.k[buf][kk][p0];
#pragma unroll
      for (int j = 0; j < 8; j++) cp_async16(dst + 64 * j, ok ? src + 64 * j : src, ok);
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sm(&S.full[buf])) : "memory");
  };
  if (cc < ce && grp == 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);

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
    mb_wait(&S.full[buf], (ti >> 1) & 1);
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
    cc = ncc, off = noff;
  }
  if (pc > 0) return;
  if (G == 1) {  // the whole row: o / l
    bar_sync(bg, 128);  // the group's last fold factors read
    if (sl == 0) S.fa[grp][sh] = al, S.fm[grp][sh] = am == -INFINITY;
    bar_sync(bg, 128);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int d = 128 * wg + 8 * j + 2 * t;
      emit_final(P, r, hb + g, d, ac[j][0], ac[j][1], S.fa[grp][g], S.fm[grp][g]);
      emit_final(P, r, hb + g + 8, d, ac[j][2], ac[j][3], S.fa[grp][g + 8], S.fm[grp][g + 8]);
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

// the fold's rest of one (row, head): grid M · 32, 128 threads × 4 dims — from piece 0's state, fold_ml over the stored
// chunks in order, fold_o of each dim in the same order, then o / l. A programmatic dependent of k_dec.
__global__ void __launch_bounds__(128) k_dec_fold(AttnP P) {
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, h32 = blockIdx.x % kMlaHeads, r = blockIdx.x / kMlaHeads, grp = h32 >> 4, h = h32 & 15;
  const int nch = P.nch;
  const float* wrow = P.ws + (size_t)r * (nch + 1) * kSlot;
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
  emit_final(P, r, h32, 4 * tid, v.x, v.y, fl_, none);
  emit_final(P, r, h32, 4 * tid + 2, v.z, v.w, fl_, none);
}

// ================================================================================================================
// Attention, kPrefill: grid M, 288 threads = two 16-head groups of 4 consumer warps (P280's turns) + a producer warp
// (key rows by TMA bulk copies, L2 evict_last, into 4 tile buffers of 16 keys; full / empty mbarriers).
// ================================================================================================================
namespace pf {
constexpr int KT = 16, NB = 4, kThr = 288;

struct Smem {
  bf16 k[NB][KT][kRS];
  float s[2][4][16][KT + 4];  // [group][dims quarter][head][key]
  bf16 p[2][16][KT + 8];
  float f[2][16];             // the tile's 2^(ref' − ref) per head
  float fin[2][16];           // final: the scale per head
  int key[kListPad];
  int wcnt[9], nkey;
  int n[NB];                  // keys of the tile in buffer b (0: the row's end)
  uint64_t full[NB], empty[NB];
};

__global__ void __launch_bounds__(kThr, 1) k_pf(AttnP P) {
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r = blockIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], 1), mb_init(&S.empty[b], 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  pdl_wait();
  const int slot = __ldg(P.slot + r);

  // consumers: Q fragments first (in flight during the list compaction)
  const int grp = (warp >> 2) & 1, wg = warp & 3, kq = wg;  // QK: dims 128·kq …, the tile's 16 keys
  const int hb = 16 * grp;
  uint32_t qb[2][8][2];
  if (warp < 8) {
    const bf16* q0 = P.q + ((size_t)r * kMlaHeads + hb + g) * kMlaLat + 128 * kq + 2 * t;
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
        mb_expect(&S.full[b], uint32_t(n) * (kMlaLat * 2));
      }
      __syncwarp();
      if (lane < n) bulk_row<kMlaLat * 2>(&S.k[b][lane][0], P.c.kv + (size_t)code * kMlaLat, &S.full[b], pol);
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
    mb_wait(&S.full[b], (ti / NB) & 1);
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

  // output: o · (2^(ref − m) / l) a head (no keys: 0)
  if (lane < 16 && kg == 0) S.fin[grp][sh] = m == -INFINITY ? 0.f : __fdiv_rn(ex2(__fsub_rn(rp, m)), l);
  bar_sync(bg, 128);
  const float c0 = S.fin[grp][g], c1 = S.fin[grp][g + 8];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float c = hf ? c1 : c0;
      const float x0 = __fmul_rn(o[j][2 * hf], c), x1 = __fmul_rn(o[j][2 * hf + 1], c);
      const size_t i = ((size_t)r * kMlaHeads + hb + g + 8 * hf) * kMlaLat + d;
      if (P.o) __stcs(reinterpret_cast<unsigned int*>(P.o + i), pack2(x0, x1));
      if (P.o32) __stcs(reinterpret_cast<float2*>(P.o32 + i), make_float2(x0, x1));
    }
  }
}
}  // namespace pf

__global__ void __launch_bounds__(64) k_kv_store(const bf16* __restrict__ kvn, long ldk, const int* __restrict__ slot,
                                                 const int* __restrict__ pos, MlaCache c) {
  pdl_launch();
  pdl_wait();
  const int m = blockIdx.x, i = threadIdx.x;  // 64 threads × 16 B
  const int row = cache_row(c, __ldg(slot + m), __ldg(pos + m));
  reinterpret_cast<uint4*>(c.kv + (size_t)row * kMlaLat)[i] = reinterpret_cast<const uint4*>(kvn + (size_t)m * ldk)[i];
}

// ---- host helpers ----------------------------------------------------------------------------------------------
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
void run_bmm_dec(const bf16* x, long xm, const bf16* kvb, int M, bf16* y, long ym, cudaStream_t s) {
  constexpr int N = TRANS ? kMlaLat : kMlaV;
  constexpr size_t smem = sizeof(BmmDecSmem<K, NB, TRANS, XB>);
  static bool attr = false;
  if (!attr) set_smem(k_bmm_dec<K, NB, TRANS, XB>, smem), attr = true;
  launch(k_bmm_dec<K, NB, TRANS, XB>, dim3(kMlaHeads * N / NB, 1), dim3(128), smem, s, x, xm, kvb, M, M, y, ym);
}

template <bool TRANS>
void run_bmm_pf(const bf16* x, long xm, const bf16* kvb, int M, bf16* y, long ym, cudaStream_t s) {
  constexpr int N = TRANS ? kMlaLat : kMlaV;
  constexpr size_t smem = sizeof(BmmPfSmem<TRANS>);
  static bool attr = false;
  if (!attr) set_smem(k_bmm_pf<TRANS>, smem), attr = true;
  launch(k_bmm_pf<TRANS>, dim3(kMlaHeads * N / 64, cdiv(M, 64)), dim3(128), smem, s, x, xm, kvb, M, y, ym);
}

}  // namespace

void mla_absorb(const bf16* q, long ldq, const bf16* kvb, int M, bf16* q_lat, MlaKind kind, cudaStream_t s) {
  (void)kind;  // the same bits in both kinds: M picks the kernel
  if (M <= 0) return;
  if (ldq % 8) qlog::fail("mla", "absorb: ldq %ld", ldq);
  const long ym = (long)kMlaHeads * kMlaLat;
  if (M <= 16) run_bmm_dec<kMlaNope, 64, true, 1>(q, ldq, kvb, M, q_lat, ym, s);
  else if (M <= kMlaMaxDecRows) run_bmm_dec<kMlaNope, 64, true, 2>(q, ldq, kvb, M, q_lat, ym, s);
  else run_bmm_pf<true>(q, ldq, kvb, M, q_lat, ym, s);
}

void mla_vup(const bf16* o_lat, const bf16* kvb, int M, bf16* o, long ldo, MlaKind kind, cudaStream_t s) {
  (void)kind;
  if (M <= 0) return;
  if (ldo % 8 || ldo < (long)kMlaHeads * kMlaV) qlog::fail("mla", "vup: ldo %ld", ldo);
  const long xm = (long)kMlaHeads * kMlaLat;
  if (M <= 16) run_bmm_dec<kMlaLat, 16, false, 1>(o_lat, xm, kvb, M, o, ldo, s);
  else if (M <= kMlaMaxDecRows) run_bmm_dec<kMlaLat, 16, false, 2>(o_lat, xm, kvb, M, o, ldo, s);
  else run_bmm_pf<false>(o_lat, xm, kvb, M, o, ldo, s);
}

size_t mla_ws_bytes() { return (size_t)kPieceRows * (kMaxCh + 1) * kSlot * sizeof(float); }

void mla_attn(const bf16* q_lat, const int* list, int ld, const int* cnt, const int* slot, int M, MlaCache c,
              bf16* o_lat, float* o32, void* ws, MlaKind kind, cudaStream_t s) {
  if (M <= 0) return;
  if (ld <= 0 || ld > kMlaLd) qlog::fail("mla", "attn: list row %d", ld);
  AttnP P;
  P.q = q_lat, P.list = list, P.cnt = cnt, P.ld = ld, P.nch = cdiv(ld, kMlaChunk), P.slot = slot, P.c = c, P.o = o_lat;
  P.o32 = o32, P.M = M, P.ws = static_cast<float*>(ws);
  if (kind == kMlaPrefill) {
    constexpr size_t smem = sizeof(pf::Smem);
    static bool attr = false;
    if (!attr) set_smem(pf::k_pf, smem), attr = true;
    P.G = 1;
    launch(pf::k_pf, dim3(M), dim3(pf::kThr), smem, s, P);
    return;
  }
  if (M > kMlaMaxDecRows) qlog::fail("mla", "attn: %d decode rows > %d", M, kMlaMaxDecRows);
  // pieces a row: one wave of CTAs (one an SM) for M ≤ 23 rows, ≤ the chunks; 1 from 24 rows (HY4 P561's measured rule)
  P.G = M > kPieceRows ? 1 : std::max(1, std::min(P.nch, sm_count() / M));
  if (P.G > 1 && !ws) qlog::fail("mla", "attn: no workspace");
  constexpr size_t smem = sizeof(DecSmem);
  static bool attr = false;
  if (!attr) set_smem(k_dec, smem), attr = true;
  launch(k_dec, dim3(M * P.G), dim3(256), smem, s, P);
  if (P.G > 1) launch(k_dec_fold, dim3(M * kMlaHeads), dim3(128), 0, s, P);
}

void mla_kv_store(const bf16* kvn, long ldk, const int* slot, const int* pos, int M, MlaCache c, cudaStream_t s) {
  if (M <= 0) return;
  if (ldk % 8) qlog::fail("mla", "kv_store: ldk %ld", ldk);
  launch(k_kv_store, dim3(M), dim3(64), 0, s, kvn, ldk, slot, pos, c);
}

}  // namespace glm53f
