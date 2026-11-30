// fmt_nvfp4_a4.cuh — format policy fmt_nvfp4_a4 for the MoE skeleton (included by moe.cu after fmt_nvfp4.cuh): NVFP4
// weights × NVFP4 activations (W4A4, the checkpoint's `NVFP4` label for the decoder experts), native block-scaled MMA
// mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::4X (e2m1 × e2m1, ue4m3 per 16 k, fp32 accumulate).
//
// Fragments (measured on GB10 with moe_probe_a4, lane g = lane / 4, t = lane % 4; a k64 row segment = 32 bytes of the
// row-major e2m1 codes, low nibble = lower k):
//   A a0 = row g bytes 4t … 4t+3, a1 = row g+8 bytes 4t …, a2 = row g bytes 16+4t …, a3 = row g+8 bytes 16+4t …
//   B b0 = column g bytes 4t …, b1 = column g bytes 16+4t …        (a token row of the quantized activation, as stored)
//   sfa = the 4 ue4m3 scales (k blocks 0 … 3 in bytes 0 … 3) of A row g + 8·(lane & 1); sfb = those of B column g
//   D  d0, d1 = (row g, columns 2t, 2t+1), d2, d3 = (row g+8, …)
// Weight layout: the same pair / super-chunk grid as fmt_nvfp4 (2304 B per pair per 128 k, so the same block sizes,
// queue items and prefetch depth), a super-chunk = two k64 steps kk:
//   [w = 2·kk + T][lane][16 B] = {a0, a1, a2, a3} of tile T at k64 step kk                                    2048 B
//   [lane][8 B]: lane (g, t) holds k64 step kk = t >> 1, tile T = t & 1: {scales of row g, scales of row g+8}    256 B
//   (a lane's sfa for (kk, T) is word lane & 1 of lane (g, 2·kk + T): two shuffles; one 256-B request)
// Activation quantization (upstream vLLM: ref_nvfp4_quant / scaled_fp4_quant semantics, the IEEE form): per row and
// 16-k block, gs = 1 / input_scale,
//   sf  = e4m3_rn(min(gs · (amax · fp32(1/6)), 448)),   os = sf ≠ 0 ? 1 / (sf · (1 / gs)) : 0,
//   q   = e2m1_rn(clamp(x · os, ±6))                    (cvt.rn.satfinite = the reference's thresholds)
// and the GEMM output = acc · α, α = weight_scale_2 · input_scale (upstream's g_alphas).
#pragma once
#include "kernels/moe/fmt_nvfp4.cuh"

namespace glm53f::moe::nvfp4a4 {

using nvfp4::kDnPairB;
using nvfp4::kDnPairs;
using nvfp4::kDnSC;
using nvfp4::kSuperB;
using nvfp4::kUpPairB;
using nvfp4::kUpPairs;
using nvfp4::kUpSC;

__device__ __forceinline__ void mma(float d[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// ---- activation quantization (one 16-k block) ------------------------------------------------------------------------
constexpr float kInv6 = 1.0f / 6.0f;  // fp32(1/6), the reference's FLOAT4_E2M1_MAX_RECIPROCAL in fp32
// block scale byte and the multiplier os for a block with absolute maximum amax (bf16 values, so exact), gs = 1/input_scale
__device__ __forceinline__ uint32_t block_scale(float amax, float gs, float rgs, float& os) {
  const float v = fminf(__fmul_rn(gs, __fmul_rn(amax, kInv6)), 448.0f);
  const uint32_t b = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_e4m3 f;
  f.__x = uint8_t(b);
  const float sf = float(f);
  os = sf != 0.f ? __frcp_rn(__fmul_rn(sf, rgs)) : 0.f;
  return b;
}
// two values → one byte of e2m1 codes (x0 in the low nibble), x · os rounded to nearest even, saturating at ±6
__device__ __forceinline__ uint32_t e2m1x2(float x0, float x1, float os) {
  const float a = __fmul_rn(x0, os), b = __fmul_rn(x1, os);
  uint16_t d;
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }" : "=h"(d) : "f"(a), "f"(b));
  return d & 0xFFu;
}

// ---- pack (device kernel): checkpoint layout → pair super-chunks ---------------------------------------------------
// grid: one thread per 16-B piece of the expert block (weights: (pair, super-chunk, w, lane); scales: (pair,
// super-chunk, two lanes))
__global__ void k_pack(nvfp4::PackSrc a) {
  constexpr int kUpW = kUpPairs * kUpSC * 4 * 32, kDnW = kDnPairs * kDnSC * 4 * 32;
  constexpr int kUpS = kUpPairs * kUpSC * 16, kDnS = kDnPairs * kDnSC * 16;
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
  auto word = [](const uint8_t* p) {  // 4 bytes, possibly unaligned rows: byte loads
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
  };
  if (id < kUpW + kDnW) {
    const bool up = id < kUpW;
    const int x = up ? id : id - kUpW, lane = x & 31, w = (x >> 5) & 3, rest = x >> 7;
    const int nsc = up ? kUpSC : kDnSC, sc = rest % nsc, pair = rest / nsc, g = lane >> 2, t = lane & 3;
    const int kk = w >> 1, T = w & 1, kb = 32 * (2 * sc + kk);  // byte offset of the k64 step in a row
    const uint8_t *r0, *r8, *dummy;
    rows(up, pair, T, g, r0, dummy);
    rows(up, pair, T, g + 8, r8, dummy);
    const uint4 v = make_uint4(word(r0 + kb + 4 * t), word(r8 + kb + 4 * t), word(r0 + kb + 16 + 4 * t),
                               word(r8 + kb + 16 + 4 * t));
    uint8_t* d = a.dst + (up ? 0 : kUpBytes) + size_t(pair) * (up ? kUpPairB : kDnPairB) + size_t(sc) * kSuperB +
                 (w * 32 + lane) * 16;
    *reinterpret_cast<uint4*>(d) = v;
  } else {
    const int y = id - kUpW - kDnW;
    const bool up = y < kUpS;
    const int x = up ? y : y - kUpS, lp = x & 15, rest = x >> 4;  // lanes 2lp, 2lp+1
    const int nsc = up ? kUpSC : kDnSC, sc = rest % nsc, pair = rest / nsc;
    uint32_t v[4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int lane = 2 * lp + h, g = lane >> 2, t = lane & 3, kk = t >> 1, T = t & 1, kq = 4 * (2 * sc + kk);
      const uint8_t *dummy, *s0, *s8;
      rows(up, pair, T, g, dummy, s0);
      rows(up, pair, T, g + 8, dummy, s8);
      v[2 * h] = word(s0 + kq);
      v[2 * h + 1] = word(s8 + kq);
    }
    uint8_t* d = a.dst + (up ? 0 : kUpBytes) + size_t(pair) * (up ? kUpPairB : kDnPairB) + size_t(sc) * kSuperB +
                 2048 + 16 * lp;
    *reinterpret_cast<uint4*>(d) = make_uint4(v[0], v[1], v[2], v[3]);
  }
}
inline int pack_threads() { return kUpPairs * kUpSC * (4 * 32 + 16) + kDnPairs * kDnSC * (4 * 32 + 16); }

}  // namespace glm53f::moe::nvfp4a4
