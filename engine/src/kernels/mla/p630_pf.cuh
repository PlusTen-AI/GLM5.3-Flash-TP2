// p630_pf.cuh — P2016 mla_pf_ws: kPrefill attention on an fp8_ds_mla cache with bf16 Q / P (runs only with P2036
// mla_pf_qp16: served prefill is FP8 Q / P, p631), the base's arithmetic bit for bit (mla.h "Bits" kPrefill: 16-key
// tiles from the row's first valid entry, the four dims quarters' m16n8k16 chains summed ((q0 + q1) + (q2 + q3)), P
// rounded against the tile's own max, the same lane sums,
// the final scale one division a head), scheduled after ERNIE P2014 (hca_attn_1p) instead of the base's k_pf:
//   · persistent CTAs (one an SM) over items i = blockIdx.x + k · gridDim.x, item = (row i / npr, head pair i % npr);
//     384 threads = 8 consumer warps (two warpgroups, setmaxnreg 184) + 4 producer warps (one warpgroup, 136):
//     2 · 184 + 136 = 3 · 168, the launch allocation of an SM quarter's three warps;
//   · the two 16-head groups run free (each group's barriers its own; the other group's warps fill an SM quarter's
//     MMA pipe while one group syncs or runs its softmax) — the base takes turns (G0 QK, G1 QK, G0 P·V, G1 P·V);
//   · producer warps: an item's list compacted (cache rows in list order, this rank's tokens) one item ahead into a
//     second key buffer; the item's tiles (then its end marker) gathered into registers two tiles ahead (8 threads a
//     key, 16-byte output pieces pp + 8i each — conflict-free stores — L2 evict_last), dequantized exactly (integer path,
//     ERNIE P2011 / P2014 dq8; a warp holding any zero / subnormal / NaN code takes the base's float conversion) into a
//     4-deep ring of 16-key bf16 K buffers (full / empty mbarriers) — the base: a TMA producer warp and two expander
//     warps converting in place;
//   · the q of the next item bulk-prefetched into L2.
// Same bits as the base (test_mla.py: P2016 vs base bitwise); a bf16 cache keeps the base kernel.
#pragma once

namespace p630 {

constexpr int KT = 16, NB = 4;
constexpr int kCW = 8, kPW = 4, kCT = 32 * kCW, kPT = 32 * kPW, kTh = kCT + kPT;  // 384 threads
constexpr int kRC = 184, kRP = 136;
static_assert(2 * kRC + kRP == 3 * 168, "setmaxnreg pool");
constexpr int kLE = (kMlaLd + kPT - 1) / kPT;  // list entries a producer thread compacts (17)
enum { kBarG0 = 1, kBarG1 = 2, kBarP = 3 };    // named barriers (0: the start's __syncthreads)

struct Smem {
  bf16 k[NB][KT][kRS];        // the K ring: stream tile i in k[i % 4]
  float s[2][4][16][KT + 4];  // [group][dims quarter][head][key]: the tile's score partials
  bf16 p[2][16][KT + 8];      // [group][head][key]: bf16(p)
  float f[2][16];             // the tile's 2^(ref' − ref) a head
  float fin[2][16];           // the item's final scale a head
  int key[2][kListPad];       // compacted cache rows of the current / next item
  int wcnt[kPW];
  int nkey[2];
  int n[NB];                  // keys of the tile in buffer b (0: the item's end marker)
  uint64_t full[NB], empty[NB];
};

__device__ __forceinline__ uint4 ldnc4(const void* a, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a), "l"(pol));
  return v;
}
__device__ __forceinline__ uint2 ldnc2(const void* a, uint64_t pol) {
  uint2 v;
  asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n" : "=r"(v.x), "=r"(v.y) : "l"(a), "l"(pol));
  return v;
}
// two e4m3 codes (bytes of x picked by sel into the high bytes of the 16-bit halves) → bf16 pair s | (E + e − 7) << 7
// | MMM << 4 (B = (e − 7) · 0x00800080, e the tile scale's biased exponent): exact for normal codes
__device__ __forceinline__ uint32_t dqi2(uint32_t x, uint32_t sel, uint32_t B) {
  const uint32_t t = __byte_perm(x, 0, sel);
  return (((t >> 4) & 0x07f007f0u) + B) | (t & 0x80008000u);
}
// bit 7 of each byte set when the 8 codes of w are all normal (E ≠ 0) and none is NaN (0x7f / 0xff)
__device__ __forceinline__ uint32_t normal8(uint2 w) {
  const uint32_t ea = ((w.x & 0x78787878u) + 0x78787878u) & ((w.y & 0x78787878u) + 0x78787878u);
  const uint32_t na = ((w.x & 0x7f7f7f7fu) + 0x01010101u) | ((w.y & 0x7f7f7f7fu) + 0x01010101u);
  return ea & ~na & 0x80808080u;
}

struct Stage {
  uint2 w[8];  // codes of 16-byte output pieces pp + 8i (dims 8(pp + 8i) … + 7) of the thread's key
  uint4 sc;    // the key's 4 tile scales (fp32 bits)
  int n;       // keys of the tile; 0: the item's end marker; −1: the stream's end
  bool ok;     // this thread's key is one of the tile's
};

// 8 codes (dims of one 16-byte piece) of a tile with scale bits sc → 8 bf16, exact; bad: set when the integer path
// does not cover them (zero / subnormal / NaN code, scale out of range)
__device__ __forceinline__ uint4 dq8i(uint2 w, uint32_t sc, uint32_t& bad) {
  const uint32_t e = (sc >> 23) & 0xFFu, B = (e - 7u) * 0x00800080u;
  bad |= (normal8(w) != 0x80808080u) | (e - 7u >= 233u);
  return make_uint4(dqi2(w.x, 0x1404, B), dqi2(w.x, 0x3424, B), dqi2(w.y, 0x1404, B), dqi2(w.y, 0x3424, B));
}
__device__ __forceinline__ uint32_t pick(uint4 v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// one key row's share of a thread (pieces pp + 8i, i < 8; piece p in tile p / 16) → bf16 row dst (zeros: !ok)
__device__ __forceinline__ void put_row(bf16* dst, const uint2* w, uint4 sc, int pp, bool ok) {
  uint4* d = reinterpret_cast<uint4*>(dst);
  uint32_t bad = 0;
  uint4 v[8];
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = dq8i(w[i], pick(sc, i >> 1), bad);
#pragma unroll
  for (int i = 0; i < 8; i++) d[pp + 8 * i] = ok ? v[i] : make_uint4(0, 0, 0, 0);
  if (__any_sync(0xffffffffu, ok && bad))  // the base's conversion
    if (ok)
#pragma unroll
      for (int i = 0; i < 8; i++) d[pp + 8 * i] = deq8(w[i], __uint_as_float(pick(sc, i >> 1)));
}

struct Producer {
  int pt, pk, pp;       // thread 0 … 127: key pk of the tile, pieces pp + 8i
  int it, tj, nk, nit;  // the stream's next item (CTA-local), its next tile, its keys; the CTA's item count
  uint64_t pol;

  // item it → S.key[it & 1], S.nkey[it & 1]: the list's entries in order, this rank's tokens as cache rows
  __device__ __forceinline__ void compact(const AttnP& P, Smem& S, int itc) {
    if (itc >= nit) return;
    const int item = blockIdx.x + itc * gridDim.x, r = item / P.npr, kb = itc & 1;
    const int slot = __ldg(P.slot + r), ld = P.ld;
    const int nv = P.cnt ? min(ld, __ldg(P.cnt + r)) : ld;
    const int* lr = P.list + (size_t)r * ld;
    const int e0 = pt * kLE;
    int c[kLE], cnt = 0;
#pragma unroll
    for (int k = 0; k < kLE; k++) {
      const int i = e0 + k;
      const int tp = i < nv ? __ldcs(lr + i) : -1;
      c[k] = tp < 0 ? -1 : cache_row(P.c, slot, tp);
      cnt += c[k] >= 0;
    }
    const int lane = pt & 31, pw = pt >> 5;
    int inc = cnt;
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, x);
      if (lane >= x) inc += v;
    }
    if (lane == 31) S.wcnt[pw] = inc;
    bar_sync(kBarP, kPT);
    int pre = inc - cnt;
    for (int w = 0; w < pw; w++) pre += S.wcnt[w];
#pragma unroll
    for (int k = 0; k < kLE; k++)
      if (c[k] >= 0) S.key[kb][pre++] = c[k];
    if (pt == kPT - 1) S.nkey[kb] = pre;
    bar_sync(kBarP, kPT);  // keys and count visible to the producers; wcnt free again
  }

  // the stream's next tile → s (loads in flight until put); at an item's end its end marker, then the next item
  // (whose keys were compacted when this one began) and the compaction of the one after it
  __device__ __forceinline__ void load(Stage& s, const AttnP& P, Smem& S) {
    s.ok = false;
    if (it >= nit) {
      s.n = -1;
      return;
    }
    const int ntile = (nk + KT - 1) / KT;
    if (tj == ntile) {
      s.n = 0;
      it++, tj = 0;
      if (it < nit) {
        nk = S.nkey[it & 1];
        compact(P, S, it + 1);  // into the buffer of the item just finished (all its loads issued)
      }
      return;
    }
    const int e = tj * KT + pk;
    s.n = min(KT, nk - tj * KT);
    s.ok = pk < s.n;
    if (s.ok) {
      const uint8_t* src = static_cast<const uint8_t*>(P.c.kv) + (size_t)S.key[it & 1][e] * kMlaRowFp8;
#pragma unroll
      for (int i = 0; i < 8; i++) s.w[i] = ldnc2(src + 8 * (pp + 8 * i), pol);
      s.sc = ldnc4(src + kMlaLat, pol);
    }
    tj++;
  }

  // stream tile ti → buffer ti % 4 once the consumers released its previous use; false at the stream's end
  __device__ __forceinline__ bool put(const Stage& s, int ti, Smem& S) const {
    if (s.n < 0) return false;
    const int b = ti % NB;
    if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
    if (s.n > 0) put_row(&S.k[b][pk][0], s.w, s.sc, pp, s.ok);
    if (pt == 0) S.n[b] = s.n;
    mb_arrive(&S.full[b]);
    return true;
  }
};

__global__ void __launch_bounds__(kTh, 1) k_pf(AttnP P) {
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nitem = P.M * P.npr;
  const int nit = nitem > (int)blockIdx.x ? (nitem - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], kPT), mb_init(&S.empty[b], kCW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  if (warp >= kCW) {  // ================= producer warps =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kRP));
    Producer Q;
    Q.pt = tid - kCT, Q.pk = Q.pt >> 3, Q.pp = Q.pt & 7, Q.it = 0, Q.tj = 0, Q.nit = nit, Q.pol = pol_last();
    Q.compact(P, S, 0);
    Q.nk = nit > 0 ? S.nkey[0] : 0;
    Q.compact(P, S, 1);
    Stage A, B;
    Q.load(A, P, S), Q.load(B, P, S);  // two tiles' raw rows in flight
    for (int ti = 0;; ti += 2) {
      if (!Q.put(A, ti, S)) break;
      Q.load(A, P, S);
      if (!Q.put(B, ti + 1, S)) break;
      Q.load(B, P, S);
    }
    return;
  }

  // ================= consumer warps =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kRC));
  const int grp = warp >> 2, wg = warp & 3, kq = wg;  // QK: dims 128·kq …, the tile's 16 keys
  const int bg = kBarG0 + grp;
  const int sh = 4 * wg + ((lane >> 2) & 3), kg = lane & 3;  // softmax (lanes 0…15): head sh, keys 4·kg …
  int ti = 0;
  for (int itc = 0; itc < nit; itc++) {
    const int item = blockIdx.x + itc * gridDim.x, r = item / P.npr, pr = item % P.npr;
    const int hb = 32 * pr + 16 * grp;
    uint32_t qb[2][8][2];
    {
      const bf16* q0 = P.q + ((size_t)r * P.H + hb + g) * kMlaLat + 128 * kq + 2 * t;
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int kk = 0; kk < 8; kk++)
          qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 8 * nt * kMlaLat + 16 * kk)),
          qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 8 * nt * kMlaLat + 16 * kk + 8));
    }
    if (tid == 0 && itc + 1 < nit) {  // the next item's q (32 heads × 1 KiB) → L2
      const int ni = item + gridDim.x, nr = ni / P.npr, np = ni % P.npr;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(P.q + ((size_t)nr * P.H + 32 * np) * kMlaLat),
                   "r"(32 * kMlaLat * 2)
                   : "memory");
    }
    float o[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m = -INFINITY, l = 0.f, rp = -INFINITY;  // max, sum (against m), o's reference
    for (;; ti++) {
      const int b = ti % NB;
      mb_wait(&S.full[b], (ti / NB) & 1);
      const int n = S.n[b];
      if (n == 0) {  // the item's end marker
        __syncwarp();
        if (lane == 0) mb_arrive(&S.empty[b]);
        ti++;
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
      bar_sync(bg, 128);  // the group's scores complete
      if (lane < 16) {    // online softmax: head sh of the group, keys 4·kg … 4·kg + 3 (4 lanes a head)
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
      bar_sync(bg, 128);  // the group's P and f complete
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
    }

    // output: o · (2^(ref − m) / l) a head (no keys: 0), and the lse
    if (lane < 16 && kg == 0) {
      S.fin[grp][sh] = m == -INFINITY ? 0.f : div_rn(ex2(__fsub_rn(rp, m)), l);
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
}

}  // namespace p630
