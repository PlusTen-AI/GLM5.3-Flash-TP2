// util.h — small host helpers of the model's loaders and buffers (model.cc, mtp.cc, dflash.cc, weights_glm.cc): one
// copy each instead of one a file.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "core/common.h"
#include "core/log.h"

namespace glm53f {

// a zeroed device array of n T (at least one element)
template <class T>
T* dmalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}

// fp32 → bf16 bits, round to nearest even; a NaN stays a NaN (quiet bit set)
inline uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}

// MXFP8 [n, k] (e4m3, ue8m0 per 32 along k) → bf16 bits, exact (3 mantissa bits times a power of two); 16 threads at most
inline std::vector<uint16_t> mx_to_bf16(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, long n, int k) {
  std::vector<uint16_t> o(size_t(n) * k);
  const int nt = std::max(1, std::min<int>(16, int(std::thread::hardware_concurrency())));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (long r = t; r < n; r += nt)
        for (int j = 0; j < k; j++)
          o[size_t(r) * k + j] =
              f2bf(e4m3_to_float(w[size_t(r) * k + j]) * ue8m0_to_float(s[size_t(r) * (k / 32) + j / 32]));
    });
  for (auto& x : th) x.join();
  return o;
}

}  // namespace glm53f
