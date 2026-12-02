// mla_dev.cuh — device helpers of the mla family (mla.cu and its patches): the latent library's primitives
// (kernels/latent/dev.cuh: MMA / ldmatrix / cp.async / mbarrier / named barriers / PDL / bulk copies), its base-2 exp
// and division, and the chunk fold with base 2 (kernels/latent/math.cuh; mla.h "Bits").
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

#include "core/common.h"
#include "kernels/latent/math.cuh"

namespace glm53f {
namespace mla_dev {

using latent::bar_arrive;
using latent::bar_sync;
using latent::bulk_row;
using latent::cp_async16;
using latent::cp_commit;
using latent::cp_wait;
using latent::div_rn;
using latent::ex2;
using latent::ldsm_x2;
using latent::ldsm_x2_t;
using latent::ldsm_x4;
using latent::ldsm_x4_t;
using latent::mb_arrive;
using latent::mb_expect;
using latent::mb_init;
using latent::mb_wait;
using latent::mma_bf16;
using latent::pack2;
using latent::pdl_launch;
using latent::pdl_wait;
using latent::pol_last;
using latent::sm;

// fold of state A (mA, lA) with partial B (mB, lB), base 2: mode 0 o = oA·fa + oB·fb, 1 o = oB (A empty), 2 o = oA
// (B empty). No contraction (explicit _rn): every kernel computes the same bits.
using latent::Fold;
using latent::fold_o;
__device__ __forceinline__ Fold fold_ml(float& mA, float& lA, float mB, float lB) {
  return latent::fold_ml<latent::Exp2>(mA, lA, mB, lB);
}

}  // namespace mla_dev
}  // namespace glm53f
