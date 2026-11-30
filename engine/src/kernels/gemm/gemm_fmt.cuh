// gemm_fmt.cuh — format policies of the GEMM skeleton (gemm.h) and the device helpers they share. A policy defines
// only what depends on the weight format:
//   · AF a_frag(uint4 word, uint32_t sc): the lane's 16-byte packed weight word of one k32 block (+ its mxfp8 scale
//     bytes) → the MMA's A operand (mxfp8: exact bf16 dequant of two k16 steps; fp8b: the e4m3 bytes as they are);
//   · wsc(a tile's staged scales, kb): the value a_frag takes as sc (mxfp8: its two rows' bytes; mxfp8_a8: its row's
//     byte — kSGroup: those scales packed and staged by whole 128-k groups);
//   · the staged activation tile (bytes an element XE, row bytes xrow(KS), 16-B chunk placement xchunk) and
//     BF b_frag(stage, row, row bytes, kb, t, scales, kq): one n8 token tile's B operand of k32 block kb (kq: its
//     index in the 128-k group; scales: the stage's 4 bytes a token — fp8b one fp32, mxfp8_a8 four ue8m0);
//   · mma(d, A, B): the MMA kind (mxfp8: 2 × m16n8k16 bf16; fp8b: m16n8k32 e4m3 with unit block scales;
//     mxfp8_a8: m16n8k32 e4m3 with the weight's and the activation's ue8m0 block scales in hardware);
//   · kStage, pscale(sw, sa), promote(acc, stage, s): whether a 128-k group's MMA chain runs into a stage accumulator
//     from 0 that then joins acc (fp8b: the fp32 scales are applied in software), or straight into acc (mxfp8);
//   · kActQ: the activation is quantized and carries 4 scale bytes a token a 128-k group — fp8b fp32 [M][k/128],
//     mxfp8_a8 ue8m0 [M][k/32]: the same byte layout, so the skeleton stages both the same way; kActMx: the latter.
// A bf16 / EXL3 policy later: a wider packed word (WV uint4 a lane a k32 block) and its own a_frag; the skeleton's
// loops, splits, folds and epilogues stay.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace glm53f {
namespace gk {

// ---- loads ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 ldg_stream(const void* p) {  // weights: read once, L1 bypassed
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {  // 16 B, zero-filled when !ok
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* smem, const void* gmem, bool ok) {  // 4 B, zero-filled when !ok
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}

// ---- MMA ------------------------------------------------------------------------------------------------------------
// D += A(16×16 bf16) · B(16×8 bf16): a0 = A[g][2t, 2t+1], a1 = A[g+8][…], a2 = A[g][2t+8, 2t+9], a3 = A[g+8][…];
// b0 = B[col g][2t, 2t+1], b1 = B[col g][2t+8, 2t+9]; d0, d1 = D[g][2t, 2t+1], d2, d3 = D[g+8][…]
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// D += A(16×32 e4m3) · B(32×8 e4m3), block scales 2^0 (the official kernels' unit-scale MXF8 MMA): a0 = A[g][4t…],
// a1 = A[g+8][4t…], a2 = A[g][16+4t…], a3 = A[g+8][16+4t…]; b0 = B[col g][4t…], b1 = B[col g][16+4t…]
__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  constexpr uint32_t kUnit = 0x7F7F7F7Fu;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kUnit), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(kUnit), "h"((uint16_t)0), "h"((uint16_t)0));
}

// D = A · B + 0 (unit block scales): a 128-k group's first MMA into a stage accumulator — the base's chain from 0
// (fmt_fp8b: the stage zeroed, then mma_e4m3) without the zeroing: the same C value, the same bits
__device__ __forceinline__ void mma_e4m3_z(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                           uint32_t b1) {
  constexpr uint32_t kUnit = 0x7F7F7F7Fu;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},{%14},{%15,%16},{%17},{%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f), "r"(kUnit),
        "h"((uint16_t)0), "h"((uint16_t)0), "r"(kUnit), "h"((uint16_t)0), "h"((uint16_t)0));
}

// D += A · B with ue8m0 block scales per 32 k: sfa = the scale of A row g + 8·(lane & 1), sfb = that of B column g
// (scale_vec::1X, byte / thread selectors 0 — the layout DeepSeekV4.1-Flash-Pico measured on GB10, ERNIE mma.cuh)
__device__ __forceinline__ void mma_mx(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// ---- numbers ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ue8m0f(uint32_t s) { return __uint_as_float(s == 0 ? 0x00400000u : (s << 23)); }
// 4 e4m3 bytes (byte 0 = lowest k) · 2^(s−127) → bf16x2 (k0, k1), (k2, k3); exact (kernels/linear dq4)
__device__ __forceinline__ void dq4(uint32_t u, float sc, uint32_t& lo, uint32_t& hi) {
  const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(u & 0xffff), __NV_E4M3));
  const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(u >> 16), __NV_E4M3));
  const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc), b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
  lo = *reinterpret_cast<const uint32_t*>(&b0);
  hi = *reinterpret_cast<const uint32_t*>(&b1);
}
// fp8b activation quantization, per_token_group_quant_fp8 (vLLM csrc, use_ue8m0 = false): the group's amax starts at
// eps; s = amax / 448 (IEEE); q = e4m3(min(max(x / s, −448), 448)) round-to-nearest-even
constexpr float kQEps = 1e-10f, kQMax = 448.f;
__device__ __forceinline__ float act_scale(float amax) { return __fdiv_rn(fmaxf(amax, kQEps), kQMax); }
__device__ __forceinline__ uint32_t act_q(float x, float s) {
  const float q = fminf(fmaxf(__fdiv_rn(x, s), -kQMax), kQMax);
  return (uint32_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}
// The fp8b activation quantization written by a producer kernel (P628: no gemm_act_quant launch): one 128-group
// held by LG = 128 / E aligned consecutive lanes of a warp, E values a lane in k order (the producer's bf16 outputs as
// floats) — gemm_act_quant's arithmetic (k_act_q8: amax from kQEps over |x|, act_scale, act_q): max is exact, so the
// lane split changes nothing — the same bytes. q: the lane's E bytes; qs: the group's scale (the group's first lane).
// Every lane of the warp calls it (shuffles).
template <int E>
__device__ __forceinline__ void act_q8_group(const float (&v)[E], uint8_t* q, float* qs) {
  constexpr int LG = 128 / E;
  static_assert(E == 4 || E == 8 || E == 16, "4, 8 or 16 values a lane");
  float m = kQEps;
#pragma unroll
  for (int i = 0; i < E; i++) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
  for (int o = LG / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float s = act_scale(m);
  uint32_t w[E / 4];
#pragma unroll
  for (int j = 0; j < E / 4; j++)
    w[j] = act_q(v[4 * j], s) | act_q(v[4 * j + 1], s) << 8 | act_q(v[4 * j + 2], s) << 16 | act_q(v[4 * j + 3], s) << 24;
  if constexpr (E == 16) *reinterpret_cast<uint4*>(q) = make_uint4(w[0], w[1], w[2], w[3]);
  else if constexpr (E == 8) *reinterpret_cast<uint2*>(q) = make_uint2(w[0], w[1]);
  else *reinterpret_cast<uint32_t*>(q) = w[0];
  if ((threadIdx.x & (LG - 1)) == 0) *qs = s;
}

// MXFP8 activation quantization, upstream vLLM _mxfp8_e4m3_quantize_torch (U:model_executor/layers/quantization/
// utils/mxfp8_utils.py, the torch path; on GB10 upstream calls FlashInfer's mxfp8_quantize instead, outside our refs):
// per 32 elements amax = max(|x|, FLT_MIN); sb = clamp(ceil(log2(amax · fl(1/448))) + 127, 0, 254) (torch divides a
// tensor by a scalar as a multiply by its float reciprocal); q = e4m3(x / 2^(sb − 127)) (|x / 2^…| ≤ 448 by
// construction; the clamp only guards ties of log2's rounding)
constexpr float kMxTiny = 1.17549435e-38f, kMxInv = 1.0f / 448.0f;
__device__ __forceinline__ uint32_t mx_scale(float amax) {
  const float sb = ceilf(log2f(__fmul_rn(fmaxf(amax, kMxTiny), kMxInv))) + 127.f;
  return (uint32_t)fminf(fmaxf(sb, 0.f), 254.f);
}
// q = e4m3(clamp(x / 2^(sb − 127))) as x · 2^(127 − sb): sb ∈ [0, 254], so the reciprocal 2^(127 − sb) is exact
// (2^−127 … 2^127, ue8m0f(254 − sb)) and the product is one correct rounding of the same real as the IEEE division —
// the same bits as act_q(x, ue8m0f(sb)) for every x (±0, subnormals, ±inf, NaN → the clamp), without the division
__device__ __forceinline__ uint32_t mx_q(float x, uint32_t sb) {
  const float q = fminf(fmaxf(__fmul_rn(x, ue8m0f(254u - sb)), -kQMax), kQMax);
  return (uint32_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

// SiluAndMulWithClamp (vLLM activation_kernels.cu packed path, alpha 1, beta 0) on the bf16 GEMM outputs hg, hu
__device__ __forceinline__ float swiglu(float hg, float hu, float lim) {
  const float g = fminf(hg, lim), u = fmaxf(fminf(hu, lim), -lim);
  const float sl = bf16r(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))));
  return bf16r(__fmul_rn(sl, __fadd_rn(u, 0.f)));
}

// ---- policies ------------------------------------------------------------------------------------------------------
struct fmt_mxfp8 {
  static constexpr int kId = 1;   // kGemmMxfp8
  static constexpr int XE = 2;    // staged activation: bf16
  static constexpr bool kActQ = false;
  static constexpr bool kStage = false;  // the k32 blocks chain straight into acc (kernels/linear's MXFP8 rule)
  static constexpr int WSB = 16;  // weight-scale bytes a (16-row tile, k32 block)
  struct AF {
    uint32_t a[8];  // k16 step 0: a[0 … 3], step 1: a[4 … 7]
  };
  struct BF {
    uint4 v;
  };
  static constexpr bool kActMx = false;
  static constexpr bool kSGroup = false;  // weight scales [tile][kb][16 B]
  // the lane's weight-scale word of k32 block kb from a tile's staged scales (wsc: the tile's first staged block):
  // byte 0 = row g's ue8m0, byte 1 = row g+8's
  __device__ static uint32_t wsc(const uint8_t* s, int kb) {
    return *reinterpret_cast<const uint16_t*>(s + kb * 16 + 2 * ((threadIdx.x & 31) >> 2));
  }
  // staged rows of KS bf16 (rb = 2·KS bytes): a quarter-warp's 16-B reads hit rows 2p, 2p+1; rows of ≥ 128 B XOR
  // their 16-B chunks by row parity (conflict-free), 64-B rows need nothing (the two rows fill the 32 banks)
  __host__ __device__ static constexpr int xrow(int KS) { return KS * 2; }
  __device__ static int xchunk(int r, int c, int rb) { return rb >= 128 ? c ^ ((r & 1) << 2) : c; }
  // word: row g k 8t … 8t+7 ‖ row g+8; sc: byte 0 = row g's ue8m0, byte 1 = row g+8's. Slot 2t+i ↔ k 8t+4j+i and
  // slot 2t+8+i ↔ k 8t+4j+2+i for k16 step j (the same permutation on both operands: the step's 16 products).
  __device__ static AF a_frag(uint4 w, uint32_t sc) {
    AF f;
    const float s0 = ue8m0f(sc & 0xff), s1 = ue8m0f((sc >> 8) & 0xff);
    dq4(w.x, s0, f.a[0], f.a[2]);
    dq4(w.z, s1, f.a[1], f.a[3]);
    dq4(w.y, s0, f.a[4], f.a[6]);
    dq4(w.w, s1, f.a[5], f.a[7]);
    return f;
  }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t*, int) {
    BF b;  // token row r, k 32kb + 8t … +7
    b.v = *reinterpret_cast<const uint4*>(st + r * rb + xchunk(r, kb * 4 + t, rb) * 16);
    return b;
  }
  __device__ static void mma(float (&d)[4], const AF& A, const BF& B) {
    mma_bf16(d, A.a[0], A.a[1], A.a[2], A.a[3], B.v.x, B.v.y);
    mma_bf16(d, A.a[4], A.a[5], A.a[6], A.a[7], B.v.z, B.v.w);
  }
  __device__ static float pscale(float, float) { return 1.f; }
  __device__ static void promote(float& acc, float st, float) { acc += st; }
};

struct fmt_fp8b {
  static constexpr int kId = 2;  // kGemmFp8b
  static constexpr int XE = 1;   // staged activation: e4m3 (+ fp32 scale a token a group)
  static constexpr bool kActQ = true;
  static constexpr bool kStage = true;  // a group's chain from 0, then acc = fma(stage, sw · sa, acc)
  static constexpr int WSB = 0;  // weight scales: fp32 a (tile, 128-k group)
  static constexpr bool kSGroup = false;
  struct AF {
    uint32_t a[4];
  };
  struct BF {
    uint32_t b0, b1;
  };
  // staged rows of KS e4m3 padded by 16 B (row strides 80 / 144 B = 20 / 36 words: the 4-byte fragment reads of
  // rows g = 0 … 7, t = 0 … 3 hit 32 distinct banks)
  __host__ __device__ static constexpr int xrow(int KS) { return KS + 16; }
  __device__ static int xchunk(int, int c, int) { return c; }
  __device__ static AF a_frag(uint4 w, uint32_t) { return AF{{w.x, w.y, w.z, w.w}}; }
  static constexpr bool kActMx = false;
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t*, int) {
    const uint8_t* p = st + r * rb + kb * 32 + 4 * t;
    return BF{*reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 16)};
  }
  __device__ static void mma(float (&d)[4], const AF& A, const BF& B) {
    mma_e4m3(d, A.a[0], A.a[1], A.a[2], A.a[3], B.b0, B.b1);
  }
  __device__ static float pscale(float sw, float sa) { return __fmul_rn(sw, sa); }
  __device__ static void promote(float& acc, float st, float s) { acc = __fmaf_rn(st, s, acc); }
};

// fp8b with the activation staged in rows of exactly KS bytes, 16-B chunks XOR-swizzled by the row instead of the
// 16-B row pad (P621's 128-k stages: with the pad two stages of 128 × 64 exceed 49 KB, 2 CTAs an SM). 128-B rows:
// chunk c ^ (r & 7) — the 4-byte fragment reads of rows g = 0 … 7, t = 0 … 3 hit 32 distinct banks; 64-B rows:
// c ^ ((r >> 1) & 3). The same bytes as fmt_fp8b reach the same MMAs: same arithmetic, same bits.
struct fmt_fp8b_sw : fmt_fp8b {
  __host__ __device__ static constexpr int xrow(int KS) { return KS; }
  __device__ static int xchunk(int r, int c, int rb) {
    return rb >= 128 ? c ^ (r & 7) : rb == 64 ? c ^ ((r >> 1) & 3) : c;
  }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t*, int) {
    const uint8_t* row = st + r * rb + 4 * t;
    return BF{*reinterpret_cast<const uint32_t*>(row + xchunk(r, 2 * kb, rb) * 16),
              *reinterpret_cast<const uint32_t*>(row + xchunk(r, 2 * kb + 1, rb) * 16)};
  }
};

// MXFP8 W8A8 (the checkpoint's MXFP8 as labelled): the activation MXFP8 (mx_scale / mx_q), m16n8k32 with both ue8m0
// scales in hardware, chained straight into acc. Slot permutation of a k32 block on both operands: slots 4t … 4t+3 ↔
// k 8t … 8t+3, slots 16+4t … ↔ k 8t+4 … 8t+7 (one scale a 32-k block: the products and their scales are the block's
// whatever the slot), so a lane's B operand is 8 contiguous bytes of its token row. Packed at upload (gemm_make) in
// the MMA's own order — lane word = a0 a1 a2 a3 = row g k 8t … 8t+3 | row g+8 k 8t … | row g k 8t+4 … | row g+8 k
// 8t+4 … (one 16-B load is the A operand, no register shuffles) — and the weight scales per (16-row tile, 128-k group)
// as 64 B [16 rows][4 k32 blocks] (a lane's 4 blocks of its row in one 32-bit word; the same 16 B a tile a k32 block,
// so a tile's scales stay nkb · 16 contiguous bytes from any group boundary).
struct fmt_mxfp8_a8 {
  static constexpr int kId = 3;  // kGemmMxfp8A8
  static constexpr int XE = 1;
  static constexpr bool kActQ = true;
  static constexpr bool kActMx = true;
  static constexpr bool kStage = false;
  static constexpr int WSB = 16;  // weight-scale bytes a (16-row tile, k32 block)
  static constexpr bool kSGroup = true;  // … staged by whole 128-k groups ([tile][group][16 rows][4 blocks])
  struct AF {
    uint32_t a[4], sf;
  };
  struct BF {
    uint32_t b0, b1, sf;
  };
  // the lane's MMA scale byte (row g + 8·(lane & 1): the scale_vec::1X A layout, mma_mx) of k32 block kb, from a
  // tile's staged scales starting at a group boundary
  __device__ static int srow() { return ((threadIdx.x & 31) >> 2) + 8 * (threadIdx.x & 1); }
  __device__ static uint32_t wsc(const uint8_t* s, int kb) { return s[(kb >> 2) * 64 + srow() * 4 + (kb & 3)]; }
  // staged rows of KS e4m3 (rb = KS): a half-warp's 8-B reads hit rows 4p … 4p+3, 32 B each; 128-B rows XOR their
  // 16-B chunks by 2·(r & 3), 64-B rows by 2·((r >> 1) & 1), 32-B rows need nothing — conflict-free
  __host__ __device__ static constexpr int xrow(int KS) { return KS; }
  __device__ static int xchunk(int r, int c, int rb) {
    return rb >= 128 ? c ^ ((r & 3) << 1) : rb == 64 ? c ^ (((r >> 1) & 1) << 1) : c;
  }
  __device__ static AF a_frag(uint4 w, uint32_t sc) {  // sc: wsc()
    return AF{{w.x, w.y, w.z, w.w}, sc};
  }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t* xs, int kq) {
    const uint2 v = *reinterpret_cast<const uint2*>(st + r * rb + xchunk(r, kb * 2 + (t >> 1), rb) * 16 + (t & 1) * 8);
    return BF{v.x, v.y, xs[r * 4 + kq]};
  }
  __device__ static void mma(float (&d)[4], const AF& A, const BF& B) {
    mma_mx(d, A.a[0], A.a[1], A.a[2], A.a[3], B.b0, B.b1, A.sf, B.sf);
  }
  __device__ static float pscale(float, float) { return 1.f; }
  __device__ static void promote(float& acc, float st, float) { acc += st; }
};

}  // namespace gk
}  // namespace glm53f
