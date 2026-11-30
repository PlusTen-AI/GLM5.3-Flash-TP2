// gemm_pf.cuh — the prefill-kind kernel of the GEMM skeleton (gemm.h), any format policy P (gemm_fmt.cuh). Included
// by gemm.cu. Ported from ERNIE f8 P031 / P103–P105 / P133 / P134 (128-row weight tiles of 64 × 32 warp tiles, a
// 3-stage cp.async pipeline of both operands, weights before griddepcontrol.wait, the late wait of chained GEMMs,
// grouped raster, epilogues in the store, the SwiGLU + next quantization in the gate/up store) and generalized by the
// policy; the 256 × 64 tile holds 128 SwiGLU features so the next quantization's 128-group is CTA-local (no cluster).
//
// Arithmetic (gemm.h, prefill kind): every output element is one chain over all K, no K split — mxfp8: the k32 blocks
// in ascending k straight into acc from 0; fp8b: 128-k groups in ascending k, a group's 4 k32 blocks from 0 into the
// stage accumulator, P::promote into acc. The tile, the raster, the chunk and the other rows change nothing:
// deterministic and chunk-size invariant (and equal to the dec kind where L.split == 1).
//
// CTA = BN weight rows × BM tokens, warps (BN / 64) × (BM / (8·NJ)), warp tile 64 × 8·NJ (4 m16 × NJ n8 MMA tiles:
// each A fragment used NJ times, each B fragment 4 times); stages of KS k (KS / 32 k32 blocks): weights [BN/16 tiles]
// [KS/32 blocks][512 B] as packed (+ mxfp8 scales [tile][KS/32][16 B], fp8b group scales [tile] fp32), activation
// [BM][xrow] (+ fp8b scales [BM] fp32 of the stage's group).
#pragma once

namespace glm53f {
namespace gpf {
using namespace gk;

constexpr int GM = 8;   // token tiles a raster group

template <class P, int BN_, int BM_, int ST_, int KS_, int NJ_, int EPP_ = 1>
struct Cfg {
  static constexpr int BN = BN_, BM = BM_, ST = ST_, KS = KS_, NJ = NJ_, KK = KS / 32, EPP = EPP_;
  static constexpr int WR = BN / 64, WC = BM / (8 * NJ), NW = WR * WC, NTH = NW * 32;
  static constexpr int RB = P::xrow(KS);
  static constexpr int TS = KK * 512;                        // a tile's weights a stage
  static constexpr int WB = BN / 16 * TS;                    // weights a stage
  static constexpr int WSB = BN / 16 * KK * P::WSB;          // mxfp8 scales a stage
  static constexpr int WGB = P::kActQ && P::WSB == 0 ? BN / 16 * 4 : 0;  // fp8b weight group scales
  static constexpr int XB = BM * RB, XSB = P::kActQ ? BM * 4 : 0;
  static constexpr int STAGE = WB + WSB + WGB + XB + XSB;
  static constexpr int ES = BN + 4;  // epilogue tile row (fp32)
  static constexpr int EB = BM / EPP * ES * 4;  // epilogue pass bytes
  static constexpr int SMEM = ST * STAGE > EB ? ST * STAGE : EB;
  static_assert(STAGE % 16 == 0 && SMEM <= 99 * 1024 && WR * 64 == BN && WC * 8 * NJ == BM, "tile");
};

struct Part {
  const uint8_t* w;
  const uint8_t* ws;
  int n, npad, glu, nt0, ntiles;  // nt0: first tile of the launch's tile space
  int epi;
  void* y;
  int ldy;
  const bf16* e;
  int lde;
  uint8_t* q;
  void* qs;  // kEpiGluQ scales: fp8b fp32 [M][ldq / 128], mxfp8_a8 ue8m0 [M][ldq / 32]
  int ldq;
};
struct Args {
  Part p[kGemmMaxParts];
  int np, k, M, ntiles, mtiles;
  const uint8_t* x;  // mxfp8 bf16 / fp8b e4m3 rows, row stride ldx bytes
  long ldx;
  const float* xs;  // activation scales, 4 bytes a token a 128-k group (fp8b fp32, mxfp8_a8 4 × ue8m0): [M][ldxs]
  int ldxs;
  float lim;
};

template <class P, int BN, int BM, int ST, int KS, int NJ, int EPP, bool LATE>
__global__ void __launch_bounds__(Cfg<P, BN, BM, ST, KS, NJ, EPP>::NTH, 1) k_pf(Args a) {
  using C = Cfg<P, BN, BM, ST, KS, NJ, EPP>;
  constexpr int KK = C::KK, TS = C::TS;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp / C::WC, wcol = warp - wrow * C::WC;
  // grouped raster: GM token tiles × every weight tile, weight tiles slow, token tiles fast inside a group
  const int per = GM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * GM, gsz = min(GM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, ntg = rem / gsz;
  Part P_ = a.p[0];
#pragma unroll
  for (int i = 1; i < kGemmMaxParts; i++)
    if (i < a.np && ntg >= a.p[i].nt0) P_ = a.p[i];
  const int nl = ntg - P_.nt0, row0 = nl * BN, tok0 = mt * BM;
  const int KB = a.k >> 5, KG = a.k >> 7, nst = a.k / KS, tiles16 = P_.npad >> 4;

  auto stage = [&](int buf) { return sm + buf * C::STAGE; };
  auto load_w = [&](int s, int buf) {
    uint8_t* d = stage(buf);
    for (int c = tid; c < BN / 16 * (TS / 16); c += C::NTH) {  // TS bytes a tile a stage, contiguous when packed
      const int tl = c / (TS / 16), cc = c % (TS / 16), T = (row0 >> 4) + tl;
      const bool ok = T < tiles16;
      cp16(d + tl * TS + cc * 16, P_.w + ((size_t)(ok ? T : 0) * KB + s * KK) * 512 + cc * 16, ok);
    }
    if constexpr (P::WSB > 0) {
      for (int c = tid; c < BN / 16 * KK; c += C::NTH) {
        const int tl = c / KK, j = c % KK, T = (row0 >> 4) + tl;
        const bool ok = T < tiles16;
        cp16(d + C::WB + c * 16, P_.ws + ((size_t)(ok ? T : 0) * KB + s * KK + j) * 16, ok);
      }
    } else {
      for (int c = tid; c < BN / 16; c += C::NTH) {
        const int T = (row0 >> 4) + c;
        const bool ok = T < tiles16;
        cp4(d + C::WB + c * 4, reinterpret_cast<const float*>(P_.ws) + (size_t)(ok ? T : 0) * KG + s * KS / 128, ok);
      }
    }
  };
  auto load_x = [&](int s, int buf) {
    uint8_t* d = stage(buf) + C::WB + C::WSB + C::WGB;
    constexpr int CH = KS * P::XE / 16;
    for (int c = tid; c < BM * CH; c += C::NTH) {
      const int r = c / CH, ch = c - r * CH, tok = tok0 + r;
      const bool ok = tok < a.M;
      cp16(d + r * C::RB + P::xchunk(r, ch, C::RB) * 16,
           a.x + (size_t)(ok ? tok : 0) * a.ldx + (size_t)s * KS * P::XE + ch * 16, ok);
    }
    if constexpr (P::kActQ) {
      for (int r = tid; r < BM; r += C::NTH) {
        const int tok = tok0 + r;
        const bool ok = tok < a.M;
        cp4(d + C::XB + r * 4, a.xs + (size_t)(ok ? tok : 0) * a.ldxs + s * KS / 128, ok);
      }
    }
  };

  // prologue: the first stages' weights before the wait, the activation after it (LATE: before it too)
#pragma unroll
  for (int i = 0; i < ST - 1; i++)
    if (i < nst) load_w(i, i);
  if constexpr (!LATE) pdl_wait();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nst) load_x(i, i);
    cp_commit();
  }


  float acc[4][NJ][4], sa[4][NJ][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = sa[i][j][e] = 0.f;

  for (int s = 0; s < nst; s++) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (s + ST - 1 < nst) {
      load_w(s + ST - 1, (s + ST - 1) % ST);
      load_x(s + ST - 1, (s + ST - 1) % ST);
    }
    cp_commit();
    const uint8_t* W = stage(s % ST);
    const uint8_t* X = W + C::WB + C::WSB + C::WGB;
#pragma unroll
    for (int kb = 0; kb < KK; kb++) {
      typename P::BF B[NJ];
#pragma unroll
      for (int nj = 0; nj < NJ; nj++)
        B[nj] = P::b_frag(X, wcol * 8 * NJ + nj * 8 + g, C::RB, kb, t, X + C::XB, (s % (128 / KS)) * KK + kb);
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        const int tl = wrow * 4 + mi;
        const uint4 wv = *reinterpret_cast<const uint4*>(W + tl * TS + kb * 512 + lane * 16);
        uint32_t sc = 0;
        if constexpr (P::WSB > 0) sc = *reinterpret_cast<const uint16_t*>(W + C::WB + (tl * KK + kb) * 16 + 2 * g);
        const typename P::AF A = P::a_frag(wv, sc);
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) P::mma(P::kStage ? sa[mi][nj] : acc[mi][nj], A, B[nj]);
      }
    }
    if (P::kStage && (s + 1) % (128 / KS) == 0) {  // a 128-k group ends: promote
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        float sw = 0.f;
        if constexpr (P::kActQ) sw = reinterpret_cast<const float*>(W + C::WB)[wrow * 4 + mi];
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
          float s0 = 1.f, s1 = 1.f;
          if constexpr (P::kActQ) {
            const float* as = reinterpret_cast<const float*>(X + C::XB) + wcol * 8 * NJ + nj * 8 + 2 * t;
            s0 = P::pscale(sw, as[0]), s1 = P::pscale(sw, as[1]);
          }
          P::promote(acc[mi][nj][0], sa[mi][nj][0], s0);
          P::promote(acc[mi][nj][1], sa[mi][nj][1], s1);
          P::promote(acc[mi][nj][2], sa[mi][nj][2], s0);
          P::promote(acc[mi][nj][3], sa[mi][nj][3], s1);
          sa[mi][nj][0] = sa[mi][nj][1] = sa[mi][nj][2] = sa[mi][nj][3] = 0.f;
        }
      }
    }
  }

  // epilogue: E[token][row] fp32 (aliases the pipeline) in EPP passes of EP tokens, the store with the epilogue
  cp_wait<0>();
  __syncthreads();
  if constexpr (LATE) pdl_wait();
  constexpr int EP = BM / C::EPP;
  float* E = reinterpret_cast<float*>(sm);
  const int nf = P_.glu ? BN / 2 : BN;  // output features of the tile
  const int f0 = P_.glu ? nl * (BN / 2) : row0;
  const int nout = P_.glu ? P_.n / 2 : P_.n;
#pragma unroll 1
  for (int pass = 0; pass < C::EPP; pass++) {
    if (pass) __syncthreads();  // the previous pass's readers are done
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int nj = 0; nj < NJ; nj++) {
        const int r = wrow * 64 + mi * 16 + g, m = wcol * 8 * NJ + nj * 8 + 2 * t - pass * EP;
        if (m < 0 || m >= EP) continue;  // (EP is a multiple of 8: m, m + 1 in the same pass)
        E[m * C::ES + r] = acc[mi][nj][0];
        E[(m + 1) * C::ES + r] = acc[mi][nj][1];
        E[m * C::ES + r + 8] = acc[mi][nj][2];
        E[(m + 1) * C::ES + r + 8] = acc[mi][nj][3];
      }
    __syncthreads();
    const int tb = tok0 + pass * EP;  // the pass's first token
    // kEpiGluQ (where the tile holds whole quantization groups: fp8b 256-row tiles, mxfp8_a8 any): a warp a token,
    // lane i holds features F·i … F·i + F − 1 of the tile's BN / 2
    constexpr int F = BN / 2 / 32, G = P::kActMx ? 32 : 128, LG = G / F;  // quantization group, lanes a group
    constexpr bool kGluQ = P::kActQ && F >= 1 && F <= 4 && LG >= 1 && LG <= 32;
    if (kGluQ && P_.epi == kEpiGluQ) {
      for (int m = warp; m < EP; m += C::NW) {
        const int tok = tb + m;
        if (tok >= a.M) break;
        float v[F], am = P::kActMx ? 0.f : kQEps;
#pragma unroll
        for (int i = 0; i < F; i++) {
          const int j = F * lane + i, bj = j >> 5, jj = j & 31;
          v[i] = swiglu(bf16r(E[m * C::ES + bj * 64 + jj]), bf16r(E[m * C::ES + bj * 64 + 32 + jj]), a.lim);
          am = fmaxf(am, fabsf(v[i]));
        }
#pragma unroll
        for (int o = LG / 2; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        uint32_t q = 0;
        const int f = f0 + F * lane;
        if constexpr (P::kActMx) {
          const uint32_t sb = mx_scale(am);
#pragma unroll
          for (int i = 0; i < F; i++) q |= mx_q(v[i], sb) << (8 * i);
          if (lane % LG == 0) reinterpret_cast<uint8_t*>(P_.qs)[(size_t)tok * (P_.ldq >> 5) + (f >> 5)] = uint8_t(sb);
        } else {
          const float sc = act_scale(am);
#pragma unroll
          for (int i = 0; i < F; i++) q |= act_q(v[i], sc) << (8 * i);
          if (lane % LG == 0) reinterpret_cast<float*>(P_.qs)[(size_t)tok * (P_.ldq >> 7) + (f >> 7)] = sc;
        }
        uint8_t* qp = P_.q + (size_t)tok * P_.ldq + f;
        if constexpr (F == 4) *reinterpret_cast<uint32_t*>(qp) = q;
        else if constexpr (F == 2) *reinterpret_cast<uint16_t*>(qp) = uint16_t(q);
        else *qp = uint8_t(q);
      }
      continue;
    }
    for (int c = tid; c < EP * (nf / 8); c += C::NTH) {
      const int m = c / (nf / 8), j8 = (c - m * (nf / 8)) * 8, tok = tb + m, f = f0 + j8;
      if (tok >= a.M || f >= nout) continue;
      float v[8];
      if (P_.glu) {
        const int bj = j8 >> 5, jj = j8 & 31;
#pragma unroll
        for (int i = 0; i < 8; i++)
          v[i] = swiglu(bf16r(E[m * C::ES + bj * 64 + jj + i]), bf16r(E[m * C::ES + bj * 64 + 32 + jj + i]), a.lim);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = E[m * C::ES + j8 + i];
      }
      if (P_.epi == kEpiF32) {
        float4* yp = reinterpret_cast<float4*>(reinterpret_cast<float*>(P_.y) + (size_t)tok * P_.ldy + f);
        yp[0] = make_float4(v[0], v[1], v[2], v[3]);
        yp[1] = make_float4(v[4], v[5], v[6], v[7]);
        continue;
      }
      if (P_.epi == kEpiAdd) {
        const uint4 eu = *reinterpret_cast<const uint4*>(P_.e + (size_t)tok * P_.lde + f);
        const uint32_t ew[4] = {eu.x, eu.y, eu.z, eu.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v[2 * i] = __fadd_rn(bf16r(v[2 * i]), __uint_as_float(ew[i] << 16));
          v[2 * i + 1] = __fadd_rn(bf16r(v[2 * i + 1]), __uint_as_float(ew[i] & 0xffff0000u));
        }
      }
      uint32_t o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        __nv_bfloat162 hb = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
        o[i] = *reinterpret_cast<uint32_t*>(&hb);
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(P_.y) + (size_t)tok * P_.ldy + f) =
          make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

}  // namespace gpf
}  // namespace glm53f
