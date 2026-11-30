// common.h — shared types and constants of the engine (GB10, sm_121a, TP=2). Math: docs/model.md.
//
// MODEL: the checkpoint's weight formats, one line each (which tensors, which format, which MMA the kernels use, and
// the format-imposed rounding points — docs/model.md), e.g.
//   <format> : <tensors> — <layout> → <MMA> (rounding: <where>)
//   bf16     : <tensors> (kernels/linear, fp32 accumulate)
// Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace glm53f {

using bf16 = __nv_bfloat16;

// ---- model constants -------------------------------------------------------------------------------------------
// MODEL: config.json's numbers the kernels and the step assembly need (checked against the config at load), e.g.
//   constexpr int kHidden = …, kLayers = …, kVocab = …, kVocabHalf = kVocab / 2;
//   constexpr int kBos = …, kEos = …;
//   constexpr float kEps = …;
//   inline bool is_<layer kind>(int i) { … }

// ---- number formats (device) -------------------------------------------------------------------------------------
__host__ __device__ inline float e4m3_to_float(uint8_t b) {
#ifdef __CUDA_ARCH__
  __nv_fp8_e4m3 x;
  x.__x = b;
  return float(x);
#else
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = (e == 0) ? (m / 8.f) * (1.f / 64.f) : (1.f + m / 8.f) * float(1 << e) / 128.f;  // bias 7
  if (e == 15 && m == 7) v = __builtin_nanf("");
  return s ? -v : v;
#endif
}
__host__ __device__ inline float ue8m0_to_float(uint8_t s) {  // 2^(s-127)
#ifdef __CUDA_ARCH__
  return __int_as_float(s == 0 ? 0x00400000 : (int(s) << 23));
#else
  union { uint32_t u; float f; } c;
  c.u = s == 0 ? 0x00400000u : (uint32_t(s) << 23);
  return c.f;
#endif
}

// ---- small helpers -----------------------------------------------------------------------------------------------
__host__ __device__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

// A bf16 / fp8 weight matrix resident on one rank (kernels/linear, carried over from the reference engine).
struct WMat {
  enum Fmt : int { BF16 = 0, MXFP8 = 1, NVFP4 = 2 } fmt = BF16;
  int n = 0, k = 0;              // logical rows (outputs) × cols (inputs) on this rank
  const void* w = nullptr;
  const uint8_t* s = nullptr;
  float g = 1.f;
};

// MODEL: the checkpoint format's own matrix descriptor (this rank's slice of a quantized linear) goes here, beside
// WMat, e.g. struct <Fmt>Mat { int in, out; const uint16_t* packed; const half* scales; };

}  // namespace glm53f
