// p633_dec.cuh — P2017 mla_dec_ws: kDec attention on an fp8_ds_mla cache with bf16 Q / P (the default form), the
// base's arithmetic bit for bit (mla.h "Bits" kDec: chunks of 128 list entries, 32-key tiles, the two m16n8k16 chains
// of 16 k16 steps over dims halves, the per-tile online softmax from a fresh state at each chunk start, the left fold
// in chunk order — pieces, the fold kernel and the workspace exactly as k_dec), scheduled as P2016:
//   · 384 threads: the list compacted by all of them (k_dec's order-preserving rounds), then two free-running 16-head
//     groups of 4 consumer warps (setmaxnreg 200; no turns — the base: G0 QK, G1 QK, G0 P·V, G1 P·V) and a producer
//     warpgroup (104): the piece's next tile gathered into registers while its buffer frees (8 threads a key, two keys each),
//     dequantized exactly (P2016's integer path; the base's conversion for a warp holding a zero / subnormal / NaN
//     code) into a 2-deep ring of 32-key bf16 buffers (full / empty mbarriers), then an end marker — the base: group 1
//     issuing cp.async rows and group 0 expanding them in place between its turns.
// Same bits as the base (test_mla.py: P2017 vs base bitwise at M 1, 6, 24, 64 — pieces and G = 1).
#pragma once

namespace p633 {

constexpr int NB = 2;
constexpr int kCW = 8, kPW = 4, kCT = 32 * kCW, kPT = 32 * kPW, kTh = kCT + kPT;  // 384 threads
constexpr int kRC = 200, kRP = 104;  // consumers hold o, the fold's ac and q (160); the producer one stage
static_assert(2 * kRC + kRP == 3 * 168, "setmaxnreg pool");
enum { kBarG0 = 1, kBarG1 = 2 };

struct Smem {
  bf16 k[NB][kKT][kRS];
  float s[2][2][16][kKT + 1];  // [group][k-half][head][key]
  bf16 p[2][16][kKT + 8];
  float f[2][16], fa[2][16], fb[2][16];
  int fm[2][16];
  int key[kListPad];
  int cs[kMaxCh + 2];
  int wcnt[kTh / 32];
  int n[NB], cc[NB], last[NB];  // the tile in buffer b: keys (0: the end marker), its chunk, the chunk's last tile
  uint64_t full[NB], empty[NB];
};

struct Stage {
  uint2 w[2][8];  // keys pk, pk + 16: codes of 16-byte output pieces pp + 8i (P2016's mapping)
  uint4 sc[2];
  int n, cc, last;
  bool ok[2];
};

__global__ void __launch_bounds__(kTh, 1) k_dec(AttnP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  if (threadIdx.x == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], kPT), mb_init(&S.empty[b], kCW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = (warp >> 2) & 1, wg = warp & 3;
  const int G = P.G, pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % P.npr, r = rp / P.npr, nch = P.nch;
  const int slot = __ldg(P.slot + r);
  const int hb = 32 * pr + 16 * grp;  // the group's first head
  float* const wrow = P.ws + (size_t)rp * (nch + 1) * kSlot;

  const int nt = wg >> 1, kh = wg & 1;  // QK: heads 8nt … of the group, dims 256kh …
  uint32_t qb[16][2];
  if (warp < kCW) {
    const bf16* qr = P.q + ((size_t)r * P.H + hb + 8 * nt + g) * kMlaLat + 256 * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 16; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  {  // compaction of the list in order (k_dec's rounds over 384 threads); cs[c] = valid entries before chunk c
    const int ld = P.ld, nv = P.cnt ? min(ld, __ldg(P.cnt + r)) : ld;
    const int* lr = P.list + (size_t)r * ld;
    constexpr int kR = (kMlaLd + kTh - 1) / kTh;
    int codes[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int i = k * kTh + tid;
      const int tp = i < nv ? __ldg(lr + i) : -1;
      codes[k] = tp < 0 ? -1 : cache_row(P.c, slot, tp);
    }
    int base = 0;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * kTh;
      if (bb >= ld) break;
      const int i = bb + tid;
      const int code = codes[k];
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < kTh / 32; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.key[pre] = code;
      if (i < ld && i % kMlaChunk == 0) S.cs[i / kMlaChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) S.cs[nch] = base;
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

  if (warp >= kCW) {  // ================= producer warpgroup =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kRP));
    const int pt = tid - kCT, pk = pt >> 3, pp = pt & 7;  // keys pk, pk + 16 of the tile, pieces pp + 8i
    if (pc > 0 && pt < 32)  // the piece's empty chunks: m = −inf (the fold skips them)
      for (int c = cb; c < ce; c++)
        if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (pt >> 4) * kSlab + 16 * kMlaLat + (pt & 15)] = -INFINITY;
    const uint64_t pol = pol_last();
    const uint8_t* const kvb = static_cast<const uint8_t*>(P.c.kv);
    int cc = cb, off = 0;
    while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
    if (cc < ce) off = S.cs[cc];
    auto load = [&](Stage& s) {  // the piece's next tile (then the end marker, then −1)
      s.ok[0] = s.ok[1] = false;
      if (cc > ce) {
        s.n = -1;
        return;
      }
      if (cc == ce) {
        s.n = 0, cc++;
        return;
      }
      const int end = S.cs[cc + 1];
      s.n = min(kKT, end - off), s.cc = cc, s.last = off + kKT >= end;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        s.ok[h] = pk + 16 * h < s.n;
        if (s.ok[h]) {
          const uint8_t* src = kvb + (size_t)S.key[off + pk + 16 * h] * kMlaRowFp8;
#pragma unroll
          for (int i = 0; i < 8; i++) s.w[h][i] = p630::ldnc2(src + 8 * (pp + 8 * i), pol);
          s.sc[h] = p630::ldnc4(src + kMlaLat, pol);
        }
      }
      if (s.last) {
        cc++;
        while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
        off = cc < ce ? S.cs[cc] : 0;
      } else {
        off += kKT;
      }
    };
    auto put = [&](const Stage& s, int ti) {
      if (s.n < 0) return false;
      const int b = ti % NB;
      if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
      if (s.n > 0) {
        p630::put_row(&S.k[b][pk][0], s.w[0], s.sc[0], pp, s.ok[0]);
        p630::put_row(&S.k[b][pk + 16][0], s.w[1], s.sc[1], pp, s.ok[1]);
      }
      if (pt == 0) S.n[b] = s.n, S.cc[b] = s.cc, S.last[b] = s.last;
      mb_arrive(&S.full[b]);
      return true;
    };
    Stage A;  // one stage: with a 2-deep ring the next tile's loads are in flight while its buffer frees
    load(A);
    for (int ti = 0;; ti++) {
      if (!put(A, ti)) break;
      load(A);
    }
    return;
  }

  // ================= consumer warps =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kRC));
  const int bg = kBarG0 + grp;
  float o[16][4], ac[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;  // softmax: head sh, keys sl + 8i
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  for (int ti = 0;; ti++) {
    const int b = ti % NB;
    mb_wait(&S.full[b], (ti / NB) & 1);
    const int n = S.n[b];
    if (n == 0) {
      __syncwarp();
      if (lane == 0) mb_arrive(&S.empty[b]);
      break;
    }
    const int cc = S.cc[b];
    const bool lastt = S.last[b];
    {  // Sᵀ partials (dims 256kh …) of keys 0…31 (two m16 tiles) × heads 8nt …
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      if (n > 16) {
#pragma unroll
        for (int kk = 0; kk < 16; kk++)
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &S.k[b][16 * mt + (lane & 15)][256 * kh + 16 * kk + (lane >> 4) * 8]);
            mma_bf16(acc[mt], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
          }
      } else {  // keys 16…31 are padding: their scores are never read
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[b][(lane & 15)][256 * kh + 16 * kk + (lane >> 4) * 8]);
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
    bar_sync(bg, 128);  // the group's scores complete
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
    bar_sync(bg, 128);  // the group's P, f (and fold factors) complete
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
            ldsm_x2_t(b0, b1, &S.k[b][16 * ks + (lane & 15)][128 * wg + 8 * j]);
            mma_bf16(o[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
          }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&S.empty[b]);  // this warp is done with buffer b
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
        store2(P, r, hb + h, d, none ? 0.f : div_rn(ac[j][2 * hf], lh), none ? 0.f : div_rn(ac[j][2 * hf + 1], lh));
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

}  // namespace p633
