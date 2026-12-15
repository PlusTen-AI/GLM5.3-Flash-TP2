// p631_q8pf.cuh — kPrefill attention with FP8 Q and P (upstream FlashInfer 0.7.4 sparse_mla_sm120 GLM53_NOPE math,
// mla.cu "FP8 Q and P"; the prefill default on an fp8 cache, off with P2036 mla_pf_qp16), the prefill rule for that
// form (11-30 session 2; not k_q8's chunk bits):
//   a row's valid entries (this rank's tokens, list order) in blocks of 64 keys from the first — ONE online softmax
//   over the row (no 128-entry chunks, no fold): per block w = 2^(s2 − m'), m' = max(m, max_block s2) (padding keys:
//   s2 = −inf → w = 0; their rows the zero row); per head and V chunk c: sc = max(max_key w·s_k,c, 1e-10) / 448,
//   wn = clamp((w · s_k,c) · (1 / sc)), hi = e4m3(wn), lo = e4m3(wn − hi); xv = MMA chain (keys 0…31: hi, lo; keys
//   32…63: hi, lo — skipped when the block has ≤ 32 keys); o = o·2^(m − m') + xv·sc; l = l·2^(m − m') + Σw (a lane's
//   16 keys in fragment order, then xor 1, xor 2); final o / l, lse = m + log2 l. Scores as k_q8:
//   qk = (((0 + acc0·(s_q0·s_k0)) + acc1·…) + …), s2 = qk · (log2 e / 16), Q per (head, 128 dims) as k_q8.
// Deterministic, chunk-size invariant: a row's chain depends on its own list, q and the cache only.
// P2018 (mla_pf8_cpa): the producer fills the ring by warp-wide cp.async instead of TMA row copies (the consumers and
// every value unchanged: bitwise the base; and no bulk copy → no driver fallback CALL in the kernel, so ptxas keeps
// setmaxnreg: consumers at 224 registers without spills — the base runs all threads at 168 with 88 B of spills).
// P2019 (mla_pf8_trim, with P2018): P's limbs without the redundant clamps, the o rescale skipped when it is × 1 — the
// same values.
//
// Schedule (after P2016 / ERNIE P2014): persistent CTAs over (row, head pair) items; 384 threads = two groups of 4
// consumer warps (16 heads each, running free; setmaxnreg 224) + a producer warpgroup (48): the item's list compacted
// into list indices (uint16), each 64-key block's rows (528 B, the zero row for padding) by TMA bulk copies into a
// 2-deep ring (full / empty mbarriers), the next block's page lookups made while waiting for its buffer. A group's
// warp w: QK of keys 16w … 16w + 15 × the group's 16 heads over all 512 dims (A = K rows, B = Q codes, ldmatrix; 8
// accumulator chains), the block's max through shared memory (one barrier), w → shared memory (second barrier); then
// P·V of V chunk c = w: P's two limbs built in registers from w (keys permuted to the ldmatrix.trans order: k-index
// 4t + i ↔ key {2t, 2t + 1, 8 + 2t, 9 + 2t}[i] within each 16), V's B fragments by ldmatrix.x4.trans of 32 keys × 16
// dims + 4 byte permutes (n-tiles of even / odd dims) — 64 e4m3 MMAs a block.
#pragma once

namespace p631 {

constexpr int QT = 64, NB = 2, RS = kMlaRowFp8;
constexpr int kCW = 8, kPW = 4, kCT = 32 * kCW, kPT = 32 * kPW, kTh = kCT + kPT;  // 384 threads
constexpr int kRC = 224, kRP = 48;
static_assert(2 * kRC + kRP <= 3 * 168, "setmaxnreg pool");
constexpr int kLE = (kMlaLd + kPT - 1) / kPT;  // list entries a producer thread compacts (17)
constexpr int WS = QT + 8;                     // w row stride (floats): conflict-free float2 reads
enum { kBarG0 = 1, kBarG1 = 2, kBarP = 3 };

struct Smem {
  uint8_t k[NB][QT][RS];   // the ring: block i of the stream in k[i % 2]
  uint8_t q[2][16][RS];    // [group][head]: 512 e4m3 codes, then the 4 fp32 tile scales
  float w[2][16][WS];      // [group][head][key]: w of the block
  float mx[2][16][4];      // [group][head][warp]: the warp's block max; at an item's end: m
  float al[2][16];         // [group][head]: 2^(m − m') of the block
  uint16_t kidx[kListPad]; // the item's valid list entries (indices into its list row)
  int wcnt[kPW];
  int nkey;
  int n[NB];
  uint64_t full[NB], empty[NB];
};

__device__ __align__(16) uint8_t zero_row[RS];  // padding keys of a block's tail: zero codes, zero scales

// P2018: 16 B global → shared by cp.async (L2 hint), and the thread's async arrive on a full barrier when its copies land
__device__ __forceinline__ void cp16(void* dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(sm(dst)), "l"(src), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void cp_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sm(bar)) : "memory");
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}

// four outputs of (row r, head h, dims d … d + 3)
__device__ __forceinline__ void store4(const AttnP& P, int r, int h, int d, float x0, float x1, float x2, float x3) {
  const size_t i = ((size_t)r * P.H + h) * kMlaLat + d;
  if (P.part) {
    if (P.part_bf16)
      *reinterpret_cast<uint2*>(static_cast<bf16*>(P.part) + i) = make_uint2(pack2(x0, x1), pack2(x2, x3));
    else *reinterpret_cast<float4*>(static_cast<float*>(P.part) + i) = make_float4(x0, x1, x2, x3);
    return;
  }
  if (P.o) *reinterpret_cast<uint2*>(P.o + i) = make_uint2(pack2(x0, x1), pack2(x2, x3));
  if (P.o32) *reinterpret_cast<float4*>(P.o32 + i) = make_float4(x0, x1, x2, x3);
}

struct Producer {
  int pt, it, nit, nk, r;
  uint64_t pol;

  __device__ __forceinline__ void compact(const AttnP& P, Smem& S) {  // item it → kidx, nkey
    const int item = blockIdx.x + it * gridDim.x;
    r = item / P.npr;
    const int ld = P.ld, nv = P.cnt ? min(ld, __ldg(P.cnt + r)) : ld;
    const int* lr = P.list + (size_t)r * ld;
    const int e0 = pt * kLE;
    int c[kLE], cnt = 0;
#pragma unroll
    for (int k = 0; k < kLE; k++) {
      const int i = e0 + k;
      const int tp = i < nv ? __ldcs(lr + i) : -1;
      c[k] = tp >= 0 && (P.c.split == 1 || ((tp >> 8) & 1) == P.c.rank) ? i : -1;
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
      if (c[k] >= 0) S.kidx[pre++] = uint16_t(c[k]);
    if (pt == kPT - 1) S.nkey = pre;
    bar_sync(kBarP, kPT);
    nk = S.nkey;
  }
  // the source row of key e of the current item (threads 0 … 63)
  __device__ __forceinline__ const uint8_t* look(const AttnP& P, const Smem& S, int e) const {
    if (e >= nk) return zero_row;
    const int tp = __ldcs(P.list + (size_t)r * P.ld + S.kidx[e]);
    const int slot = __ldg(P.slot + r);
    return static_cast<const uint8_t*>(P.c.kv) + (size_t)cache_row(P.c, slot, tp) * RS;
  }
};

// P2019: P's two limbs without the ±448 clamps — cvt.satfinite saturates to ±448 itself and |x − hi| is below half an
// e4m3 step, so for finite x (always: w ≤ 1, finite scales) the codes are p_limbs' bit for bit
__device__ __forceinline__ void p_limbs_nc(float4 x, uint32_t& hi, uint32_t& lo) {
  hi = q8::e4m3x4(x.x, x.y, x.z, x.w);
  const float4 h = q8::e4m3x4_to_f(hi);
  lo = q8::e4m3x4(__fsub_rn(x.x, h.x), __fsub_rn(x.y, h.y), __fsub_rn(x.z, h.z), __fsub_rn(x.w, h.w));
}

template <bool CPA, bool TRIM>  // P2018 mla_pf8_cpa: the block's rows by warp-wide cp.async (see the producer) · P2019
__global__ void __launch_bounds__(kTh, 1) k_pf(AttnP P) {
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nitem = P.M * P.npr;
  const int nit = nitem > (int)blockIdx.x ? (nitem - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], CPA ? kPT + 1 : 1), mb_init(&S.empty[b], kCW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  if (warp >= kCW) {  // ================= producer warpgroup =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kRP));
    Producer Q;
    Q.pt = tid - kCT, Q.nit = nit, Q.pol = pol_last(), Q.it = 0;
    int ti = 0;
    if constexpr (CPA) {
      // P2018: a block's 64 rows by 4 warps × 16 rows, a row by one warp-wide cp.async (lane i: bytes 16i … 16i + 15
      // of the 512 codes; lane r also the row's 16 scale bytes) — coalesced 512-byte requests instead of 64 TMA row
      // copies; full[b] completes on the 128 threads' async arrives + thread 0's (S.n). Lane l looks up row l & 15 of
      // the warp's slice for the blocks of parity l >> 4, two blocks ahead of their issue.
      const int lane = Q.pt & 31, pw = Q.pt >> 5, row = 16 * pw + (lane & 15), par = lane >> 4;
      for (; Q.it < nit; Q.it++) {
        Q.compact(P, S);
        const int ntile = (Q.nk + QT - 1) / QT;
        const uint8_t* src = par < ntile ? Q.look(P, S, par * QT + row) : zero_row;
        for (int j = 0; j <= ntile; j++, ti++) {  // the item's blocks, then its end marker
          const int b = ti % NB;
          if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
          if (j < ntile) {
            if (Q.pt == 0) S.n[b] = min(QT, Q.nk - j * QT);
            uint8_t* d = &S.k[b][16 * pw][0];
            const int sl = 16 * (j & 1);
#pragma unroll 4
            for (int x = 0; x < 16; x++, d += RS) {
              const uint64_t a = (uint64_t(__shfl_sync(0xffffffffu, uint32_t(uint64_t(src) >> 32), sl + x)) << 32) |
                                 __shfl_sync(0xffffffffu, uint32_t(uint64_t(src)), sl + x);
              const uint8_t* sr = reinterpret_cast<const uint8_t*>(a);
              cp16(d + 16 * lane, sr + 16 * lane, Q.pol);
              if (lane == x) cp16(d + kMlaLat, sr + kMlaLat, Q.pol);
            }
            if (par == (j & 1) && j + 2 < ntile) src = Q.look(P, S, (j + 2) * QT + row);
          } else if (Q.pt == 0) {
            S.n[b] = 0;
          }
          cp_arrive(&S.full[b]);
          if (Q.pt == 0) mb_arrive(&S.full[b]);
        }
        bar_sync(kBarP, kPT);  // (every look of this item done before the next compaction)
      }
      return;
    }
    for (; Q.it < nit; Q.it++) {
      Q.compact(P, S);
      const int ntile = (Q.nk + QT - 1) / QT;
      const uint8_t* src = Q.pt < QT && ntile > 0 ? Q.look(P, S, Q.pt) : nullptr;
      for (int j = 0; j <= ntile; j++, ti++) {  // the item's blocks, then its end marker
        const int b = ti % NB;
        if (Q.pt < QT) {
          if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
          if (j < ntile) {
            if (Q.pt == 0) {
              S.n[b] = min(QT, Q.nk - j * QT);
              mb_expect(&S.full[b], QT * RS);
            }
            __syncwarp();
            bulk_row<RS>(&S.k[b][Q.pt][0], src, &S.full[b], Q.pol);
            if (j + 1 < ntile) src = Q.look(P, S, (j + 1) * QT + Q.pt);
          } else if (Q.pt == 0) {
            S.n[b] = 0;
            mb_arrive(&S.full[b]);
          }
        }
      }
      // (the next compaction rewrites kidx: every look of this item is done — threads ≥ 64 wait at its barrier)
      bar_sync(kBarP, kPT);
    }
    return;
  }

  // ================= consumer warps =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kRC));
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127, bg = kBarG0 + grp;
  const int c = wg;  // P·V: V chunk (dims 128c …)
  int ti = 0;
  for (int itc = 0; itc < nit; itc++) {
    const int item = blockIdx.x + itc * gridDim.x, r = item / P.npr, pr = item % P.npr;
    const int hb = 32 * pr + 16 * grp;  // the group's first head of q_lat
    if (gt == 0 && itc + 1 < nit) {     // the next item's q of this group → L2
      const int ni = item + gridDim.x, nr = ni / P.npr, np = ni % P.npr;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(
                       P.q + ((size_t)nr * P.H + 32 * np + 16 * grp) * kMlaLat),
                   "r"(16 * kMlaLat * 2)
                   : "memory");
    }
    {  // Q of the group's 16 heads → e4m3 + pow2 scale per (head, 128 dims); a half warp a tile (k_q8's math)
      const bf16* qp = P.q + ((size_t)r * P.H + hb) * kMlaLat;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int v = k * 128 + gt, h = v >> 6, d0 = (v & 63) * 8;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(qp + (size_t)h * kMlaLat + d0));
        const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
        float x[8];
#pragma unroll
        for (int i = 0; i < 4; i++)
          x[2 * i] = __uint_as_float(wd[i] << 16), x[2 * i + 1] = __uint_as_float(wd[i] & 0xFFFF0000u);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) a = fmaxf(a, fabsf(x[i]));
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        uint32_t bits = __float_as_uint(div_rn(fmaxf(a, 1e-4f), 448.f));
        if (bits & 0x007FFFFFu) bits = (bits + 0x00800000u) & 0x7F800000u;
        const float s = __uint_as_float(bits), si = div_rn(1.f, s);
        if ((lane & 15) == 0) *reinterpret_cast<float*>(&S.q[grp][h][kMlaLat + 4 * (d0 >> 7)]) = s;
        *reinterpret_cast<uint2*>(&S.q[grp][h][d0]) = make_uint2(
            q8::e4m3x4(__fmul_rn(x[0], si), __fmul_rn(x[1], si), __fmul_rn(x[2], si), __fmul_rn(x[3], si)),
            q8::e4m3x4(__fmul_rn(x[4], si), __fmul_rn(x[5], si), __fmul_rn(x[6], si), __fmul_rn(x[7], si)));
      }
    }
    bar_sync(bg, 128);  // the group's Q complete

    // QK layout: keys 16·wg + g (+8), heads 8nt + 2t + i1 (hq = 2nt + i1); P·V layout: heads g | g + 8, V chunk c
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};  // running max of heads 8nt + 2t + i1 (QK layout)
    float lg = 0.f, lg8 = 0.f;                                  // running sums of heads g, g + 8 (P·V layout)
    float oE[8][4], oO[8][4];  // P·V: dims 128c + 16D + 4t + {0, 2} (E) | {1, 3} (O); heads g (0, 1) | g + 8 (2, 3)
#pragma unroll
    for (int D = 0; D < 8; D++)
#pragma unroll
      for (int e = 0; e < 4; e++) oE[D][e] = oO[D][e] = 0.f;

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
      const uint8_t* kt = &S.k[b][0][0];
      // ---- QK: keys 16·wg … × the group's 16 heads, all 512 dims (per 128-dim tile its own chain)
      {
        float acc[4][2][4];
#pragma unroll
        for (int bb = 0; bb < 4; bb++)
#pragma unroll
          for (int nt = 0; nt < 2; nt++) acc[bb][nt][0] = acc[bb][nt][1] = acc[bb][nt][2] = acc[bb][nt][3] = 0.f;
        if (16 * wg < n) {
          const uint8_t* ka = kt + (16 * wg + (lane & 15)) * RS + (lane >> 4) * 16;
          const uint8_t* qa = &S.q[grp][(lane & 7) + 8 * (lane >> 4)][((lane >> 3) & 1) * 16];
#pragma unroll
          for (int kp = 0; kp < 4; kp++)
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
              uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
              ldsm_x4(a0, a1, a2, a3, ka + 128 * bb + 32 * kp);
              ldsm_x4(b0, b1, b2, b3, qa + 128 * bb + 32 * kp);
              q8::mma_fp8(acc[bb][0], a0, a1, a2, a3, b0, b1);
              q8::mma_fp8(acc[bb][1], a0, a1, a2, a3, b2, b3);
            }
        }
        const int key0 = 16 * wg + g;
        const float4 k0 = *reinterpret_cast<const float4*>(kt + key0 * RS + kMlaLat);
        const float4 k1 = *reinterpret_cast<const float4*>(kt + (key0 + 8) * RS + kMlaLat);
        const float sk[2][4] = {{k0.x, k0.y, k0.z, k0.w}, {k1.x, k1.y, k1.z, k1.w}};
        float s2[2][4], mw[4];
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
          for (int i1 = 0; i1 < 2; i1++) {
            const float4 qv = *reinterpret_cast<const float4*>(&S.q[grp][8 * nt + 2 * t + i1][kMlaLat]);
            const float sq[4] = {qv.x, qv.y, qv.z, qv.w};
            float mm = -INFINITY;
#pragma unroll
            for (int kr = 0; kr < 2; kr++) {
              float qk = 0.f;
#pragma unroll
              for (int bb = 0; bb < 4; bb++) qk = __fadd_rn(qk, __fmul_rn(acc[bb][nt][2 * kr + i1], __fmul_rn(sq[bb], sk[kr][bb])));
              const float v = key0 + 8 * kr < n ? __fmul_rn(qk, kC) : -INFINITY;
              s2[kr][2 * nt + i1] = v;
              mm = fmaxf(mm, v);
            }
            mw[2 * nt + i1] = mm;
          }
#pragma unroll
        for (int hq = 0; hq < 4; hq++)
#pragma unroll
          for (int x = 4; x < 32; x <<= 1) mw[hq] = fmaxf(mw[hq], __shfl_xor_sync(0xffffffffu, mw[hq], x));
        if (g == 0)
#pragma unroll
          for (int hq = 0; hq < 4; hq++) S.mx[grp][8 * (hq >> 1) + 2 * t + (hq & 1)][wg] = mw[hq];
        bar_sync(bg, 128);  // the block's per-warp maxima
#pragma unroll
        for (int hq = 0; hq < 4; hq++) {
          const int h = 8 * (hq >> 1) + 2 * t + (hq & 1);
          const float4 mv = *reinterpret_cast<const float4*>(&S.mx[grp][h][0]);
          const float mn = fmaxf(m[hq], fmaxf(fmaxf(mv.x, mv.y), fmaxf(mv.z, mv.w)));
          if (g == 0 && wg == 0) S.al[grp][h] = ex2(__fsub_rn(m[hq], mn));
#pragma unroll
          for (int kr = 0; kr < 2; kr++) S.w[grp][h][key0 + 8 * kr] = ex2(__fsub_rn(s2[kr][hq], mn));
          m[hq] = mn;
        }
      }
      bar_sync(bg, 128);  // the block's w and 2^(m − m') complete
      // ---- P·V: V chunk c × the group's 16 heads × the block's keys
      {
        const float ag = S.al[grp][g], ag8 = S.al[grp][g + 8];
        // (P2019: o · 1 is o — the rescale skipped when no head of the group's warp raised its max in this block)
        if (!TRIM || !__all_sync(0xffffffffu, ag == 1.f && ag8 == 1.f)) {
#pragma unroll
          for (int D = 0; D < 8; D++) {
            oE[D][0] = __fmul_rn(oE[D][0], ag), oE[D][1] = __fmul_rn(oE[D][1], ag);
            oE[D][2] = __fmul_rn(oE[D][2], ag8), oE[D][3] = __fmul_rn(oE[D][3], ag8);
            oO[D][0] = __fmul_rn(oO[D][0], ag), oO[D][1] = __fmul_rn(oO[D][1], ag);
            oO[D][2] = __fmul_rn(oO[D][2], ag8), oO[D][3] = __fmul_rn(oO[D][3], ag8);
          }
        }
        const int nks = n > 32 ? 2 : 1;
        // v = w · s_k,c of the fragment keys 32ks + 8j + 2t + i (j < 4, i < 2), heads g (0) | g + 8 (1)
        float v[2][2][8];
        float vmx0 = 0.f, vmx1 = 0.f, ws0 = 0.f, ws1 = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int key = 32 * ks + 8 * j + 2 * t;
            const float2 w0 = *reinterpret_cast<const float2*>(&S.w[grp][g][key]);
            const float2 w1 = *reinterpret_cast<const float2*>(&S.w[grp][g + 8][key]);
            const float s0 = *reinterpret_cast<const float*>(kt + key * RS + kMlaLat + 4 * c);
            const float s1 = *reinterpret_cast<const float*>(kt + (key + 1) * RS + kMlaLat + 4 * c);
            ws0 = __fadd_rn(ws0, __fadd_rn(w0.x, w0.y)), ws1 = __fadd_rn(ws1, __fadd_rn(w1.x, w1.y));
            v[ks][0][2 * j] = __fmul_rn(w0.x, s0), v[ks][0][2 * j + 1] = __fmul_rn(w0.y, s1);
            v[ks][1][2 * j] = __fmul_rn(w1.x, s0), v[ks][1][2 * j + 1] = __fmul_rn(w1.y, s1);
            vmx0 = fmaxf(vmx0, fmaxf(v[ks][0][2 * j], v[ks][0][2 * j + 1]));
            vmx1 = fmaxf(vmx1, fmaxf(v[ks][1][2 * j], v[ks][1][2 * j + 1]));
          }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          vmx0 = fmaxf(vmx0, __shfl_xor_sync(0xffffffffu, vmx0, x));
          vmx1 = fmaxf(vmx1, __shfl_xor_sync(0xffffffffu, vmx1, x));
          ws0 = __fadd_rn(ws0, __shfl_xor_sync(0xffffffffu, ws0, x));
          ws1 = __fadd_rn(ws1, __shfl_xor_sync(0xffffffffu, ws1, x));
        }
        lg = __fadd_rn(__fmul_rn(lg, ag), ws0), lg8 = __fadd_rn(__fmul_rn(lg8, ag8), ws1);
        const float sc0 = div_rn(fmaxf(vmx0, 1e-10f), 448.f), sc1 = div_rn(fmaxf(vmx1, 1e-10f), 448.f);
        const float si0 = div_rn(1.f, sc0), si1 = div_rn(1.f, sc1);
        // A fragments (both limbs): a0 head g keys j 0, 1 · a1 head g + 8 keys j 0, 1 · a2 / a3 keys j 2, 3
        uint32_t ph[2][4], pl[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
          for (int hf = 0; hf < 2; hf++)    // keys j 2hf, 2hf + 1
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {  // head g | g + 8
              const float si = hh ? si1 : si0;
              const float* vv = &v[ks][hh][4 * hf];
              const float4 x = make_float4(__fmul_rn(vv[0], si), __fmul_rn(vv[1], si), __fmul_rn(vv[2], si),
                                           __fmul_rn(vv[3], si));
              if (TRIM) p_limbs_nc(x, ph[ks][2 * hf + hh], pl[ks][2 * hf + hh]);
              else q8::p_limbs(x, ph[ks][2 * hf + hh], pl[ks][2 * hf + hh]);
            }
#pragma unroll
        for (int jh = 0; jh < 2; jh++) {
          float xE[4][4], xO[4][4];
#pragma unroll
          for (int D = 0; D < 4; D++)
#pragma unroll
            for (int e = 0; e < 4; e++) xE[D][e] = xO[D][e] = 0.f;
#pragma unroll
          for (int ks = 0; ks < 2; ks++) {
            if (ks >= nks) break;  // keys 32…63 all padding (w = 0)
#pragma unroll
            for (int D = 0; D < 4; D++) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(r0, r1, r2, r3, kt + (32 * ks + lane) * RS + 128 * c + 16 * (4 * jh + D));
              const uint32_t e0 = prmt(r0, r1, 0x6420), o0 = prmt(r0, r1, 0x7531);
              const uint32_t e1 = prmt(r2, r3, 0x6420), o1 = prmt(r2, r3, 0x7531);
              q8::mma_fp8(xE[D], ph[ks][0], ph[ks][1], ph[ks][2], ph[ks][3], e0, e1);
              q8::mma_fp8(xE[D], pl[ks][0], pl[ks][1], pl[ks][2], pl[ks][3], e0, e1);
              q8::mma_fp8(xO[D], ph[ks][0], ph[ks][1], ph[ks][2], ph[ks][3], o0, o1);
              q8::mma_fp8(xO[D], pl[ks][0], pl[ks][1], pl[ks][2], pl[ks][3], o0, o1);
            }
          }
#pragma unroll
          for (int D = 0; D < 4; D++) {
            float* e = oE[4 * jh + D];
            float* o = oO[4 * jh + D];
            e[0] = __fadd_rn(e[0], __fmul_rn(xE[D][0], sc0)), e[1] = __fadd_rn(e[1], __fmul_rn(xE[D][1], sc0));
            e[2] = __fadd_rn(e[2], __fmul_rn(xE[D][2], sc1)), e[3] = __fadd_rn(e[3], __fmul_rn(xE[D][3], sc1));
            o[0] = __fadd_rn(o[0], __fmul_rn(xO[D][0], sc0)), o[1] = __fadd_rn(o[1], __fmul_rn(xO[D][1], sc0));
            o[2] = __fadd_rn(o[2], __fmul_rn(xO[D][2], sc1)), o[3] = __fadd_rn(o[3], __fmul_rn(xO[D][3], sc1));
          }
        }
      }
      __syncwarp();
      if (lane == 0) mb_arrive(&S.empty[b]);  // this warp is done with buffer b
    }

    // ---- the item's end: m per head (QK layout) → P·V layout; o / l, lse = m + log2 l
    if (g == 0 && wg == 0)
#pragma unroll
      for (int hq = 0; hq < 4; hq++) S.mx[grp][8 * (hq >> 1) + 2 * t + (hq & 1)][0] = m[hq];
    bar_sync(bg, 128);
    const float mg = S.mx[grp][g][0], mg8 = S.mx[grp][g + 8][0];
    if (wg == 0 && t == 0) store_lse(P, r, hb + g, mg, lg), store_lse(P, r, hb + g + 8, mg8, lg8);
    const bool none0 = mg == -INFINITY, none1 = mg8 == -INFINITY;
    auto dv = [](float x, float l, bool none) { return none ? 0.f : div_rn(x, l); };
#pragma unroll
    for (int D = 0; D < 8; D++) {
      const int d = 128 * c + 16 * D + 4 * t;
      store4(P, r, hb + g, d, dv(oE[D][0], lg, none0), dv(oO[D][0], lg, none0), dv(oE[D][1], lg, none0),
             dv(oO[D][1], lg, none0));
      store4(P, r, hb + g + 8, d, dv(oE[D][2], lg8, none1), dv(oO[D][2], lg8, none1), dv(oE[D][3], lg8, none1),
             dv(oO[D][3], lg8, none1));
    }
    bar_sync(bg, 128);  // S.mx / S.q free for the next item
  }
}

}  // namespace p631
