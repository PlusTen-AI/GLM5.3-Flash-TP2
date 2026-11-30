// fmt_nvfp4.cuh — format policy fmt_nvfp4 for the MoE skeleton (included by moe.cu): NVFP4 (e2m1 · e4m3 per 16 k ·
// fp32 global) as W4A16 — tile layout, pack, exact bf16 dequant for mma.m16n8k16, and the global-scale factor.
//
// Layout (packed at load by k_pack): a "pair" = two 16-row tiles T0, T1 that one warp computes together
//   gate/up pair i (64 an expert): T0 = gate rows 16i … 16i+15, T1 = up rows 16i … (h = SwiGLU of the pair in registers)
//   down pair j (128 an expert):   T0 = output rows 32j …, T1 = 32j + 16 …
// over K in super-chunks of 8 k-steps (128 k), 2304 B each, a pair's super-chunks contiguous:
//   [g = 0 … 3][lane 0 … 31] uint4 = {T0 word ks 2g, T1 word ks 2g, T0 word ks 2g+1, T1 word ks 2g+1}   2048 B
//   [r = 0 … 7][32 B]: byte 8g + 4h + 2t + i = e4m3 scale of tile Tt, row r + 8i, k-step 2g + h        256 B
// A lane (r = lane / 4, q = lane % 4) word at (tile, ks): the 8 e2m1 codes of its A fragment, nibbles from the low end
// [a6, a4, a2, a0, a7, a5, a3, a1] with a0,a1 = (row r, k 2q, 2q+1), a2,a3 = (r+8, 2q…), a4,a5 = (r, 2q+8…),
// a6,a7 = (r+8, 2q+8…) — so a shift + mask puts code (s, e1 e0, m) in a bf16's sign / low exponent / top mantissa bits
// = e2m1 · 2^-126 exactly. Requests: a warp's weight load = 512 B (16 B a lane); the scale block is in
// lane order (lane 4r + g's 8 B = row r, chunk g): one 256-B request, the other chunks' words by shuffle.
// Dequant (b12x native_nvfp4_scales): s = cvt.rn.bf16x2.e4m3x2 (exact, subnormal and zero scales included) × 2^119
// (exact), A = (e2m1 · 2^-126) × (s · 2^119) = e2m1 · s · 2^-7 exactly (≤ 6 significant bits, normal) in bf16;
// the fp32 accumulator then carries 2^-7, so the global scale is applied as acc · (g · 128) (exact power of two).
#pragma once
#include <cstring>

#include "kernels/moe/moe.h"

namespace glm53f::moe::nvfp4 {

constexpr int kSuperK = 8;                   // k-steps (16 k) a super-chunk
constexpr int kSuperB = 2304;                // bytes a super-chunk (pair)
constexpr int kUpSC = kH / 16 / kSuperK;     // 32 super-chunks a gate/up pair
constexpr int kDnSC = kI / 16 / kSuperK;     // 8 a down pair
constexpr int kUpPairs = kI / 16;            // 64
constexpr int kDnPairs = kH / 32;            // 128
constexpr int kUpPairB = kUpSC * kSuperB;    // 73,728
constexpr int kDnPairB = kDnSC * kSuperB;    // 18,432
constexpr float kLift = 128.f;               // 2^(126 - 119): the global scale factor's companion
static_assert(size_t(kUpPairs) * kUpPairB == kUpBytes && size_t(kDnPairs) * kDnPairB == kDnBytes, "layout");

// ---- device: loads and dequant -------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {  // bf16x2 multiply, subnormals kept
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// a lane's word (8 e2m1 codes) and its rows' scale broadcasts → A fragment (bf16x2 × 4) = e2m1 · s · 2^-7 exactly
__device__ __forceinline__ void dq(uint32_t q, uint32_t lo, uint32_t hi, uint32_t a[4]) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t w = q << (4 * j);
    a[j] = hmul2((w & 0x80008000u) | ((w & 0x70007000u) >> 6), (j & 1) ? hi : lo);
  }
}
// both tiles of a pair at k-step 2g + h (one cvt pair, shared by the two tiles)
__device__ __forceinline__ void dq_pair(const uint4& w, uint32_t sw, int h, uint32_t a0[4], uint32_t a1[4]) {
  uint32_t b;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, l; }" : "=r"(b) : "r"(sw));
  uint32_t c;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, u; }" : "=r"(c) : "r"(sw));
  b = hmul2(b, 0x7B007B00u);
  c = hmul2(c, 0x7B007B00u);
  dq(h ? w.z : w.x, __byte_perm(b, 0, 0x1010), __byte_perm(b, 0, 0x3232), a0);
  dq(h ? w.w : w.y, __byte_perm(c, 0, 0x1010), __byte_perm(c, 0, 0x3232), a1);
}

// ---- pack (device kernel): checkpoint layout → pair super-chunks -----------------------------------------------------
// word of lane (r, q) for a 16-row tile at k-step ks: rows p0 = row r, p1 = row r+8 (byte pointers of those rows)
__device__ __forceinline__ uint32_t pack_word(const uint8_t* p0, const uint8_t* p1, int ks, int q) {
  const uint32_t b0 = p0[8 * ks + q], b4 = p0[8 * ks + q + 4], c0 = p1[8 * ks + q], c4 = p1[8 * ks + q + 4];
  // nibbles from the low end: a6 a4 a2 a0 a7 a5 a3 a1 (a0 = lo(b0), a1 = hi(b0), a2 = lo(c0), a3 = hi(c0),
  // a4 = lo(b4), a5 = hi(b4), a6 = lo(c4), a7 = hi(c4))
  return (c4 & 15) | (b4 & 15) << 4 | (c0 & 15) << 8 | (b0 & 15) << 12 | (c4 >> 4) << 16 | (b4 >> 4) << 20 |
         (c0 >> 4) << 24 | (b0 >> 4) << 28;
}

struct PackSrc {  // one expert (moe.h ExpertSrc) + its destination block
  ExpertSrc s;
  uint8_t* dst;
};
// grid: one thread per 16-B output piece of the expert block (weights: uint4 of (pair, super-chunk, g, lane); scales:
// two uint4 of (pair, super-chunk, r) = 16 B halves)
__global__ void k_pack(PackSrc a) {
  constexpr int kUpW = kUpPairs * kUpSC * 4 * 32, kDnW = kDnPairs * kDnSC * 4 * 32;      // weight uint4 pieces
  constexpr int kUpS = kUpPairs * kUpSC * 8 * 2, kDnS = kDnPairs * kDnSC * 8 * 2;        // scale uint4 pieces
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= kUpW + kDnW + kUpS + kDnS) return;
  const ExpertSrc& s = a.s;
  auto rows = [&](bool up, int pair, int t, int rr, const uint8_t*& w, const uint8_t*& sc) {
    if (up) {
      const int row = 16 * pair + rr;
      w = t ? s.up + size_t(row) * s.ld_up : s.gate + size_t(row) * s.ld_gate;
      sc = t ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
    } else {
      const int row = 32 * pair + 16 * t + rr;
      w = s.down + size_t(row) * s.ld_down;
      sc = s.down_s + size_t(row) * s.ld_down_s;
    }
  };
  if (id < kUpW + kDnW) {
    const bool up = id < kUpW;
    const int x = up ? id : id - kUpW, lane = x & 31, g = (x >> 5) & 3, rest = x >> 7;
    const int nsc = up ? kUpSC : kDnSC, sc = rest % nsc, pair = rest / nsc, r = lane >> 2, q = lane & 3;
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int t = i & 1, h = i >> 1, ks = kSuperK * sc + 2 * g + h;
      const uint8_t *p0, *p1, *dummy;
      rows(up, pair, t, r, p0, dummy);
      rows(up, pair, t, r + 8, p1, dummy);
      v[i] = pack_word(p0, p1, ks, q);
    }
    uint8_t* d = a.dst + (up ? 0 : kUpBytes) + size_t(pair) * (up ? kUpPairB : kDnPairB) + size_t(sc) * kSuperB +
                 (g * 32 + lane) * 16;
    *reinterpret_cast<uint4*>(d) = make_uint4(v[0], v[1], v[2], v[3]);
  } else {
    const int y = id - kUpW - kDnW;
    const bool up = y < kUpS;
    const int x = up ? y : y - kUpS, half = x & 1, r = (x >> 1) & 7, rest = x >> 4;
    const int nsc = up ? kUpSC : kDnSC, sc = rest % nsc, pair = rest / nsc;
    uint8_t b[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int byte = 16 * half + j, g = byte >> 3, h = (byte >> 2) & 1, t = (byte >> 1) & 1, i = byte & 1;
      const uint8_t *w, *scp;
      rows(up, pair, t, r + 8 * i, w, scp);
      b[j] = scp[kSuperK * sc + 2 * g + h];
    }
    uint8_t* d = a.dst + (up ? 0 : kUpBytes) + size_t(pair) * (up ? kUpPairB : kDnPairB) + size_t(sc) * kSuperB +
                 2048 + 32 * r + 16 * half;
    uint4 o;
    memcpy(&o, b, 16);
    *reinterpret_cast<uint4*>(d) = o;
  }
}
inline int pack_threads() {
  return kUpPairs * kUpSC * (4 * 32 + 16) + kDnPairs * kDnSC * (4 * 32 + 16);
}

}  // namespace glm53f::moe::nvfp4
