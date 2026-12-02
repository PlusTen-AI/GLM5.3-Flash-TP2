// gemm.cu — GLM's build of the format GEMM library (common kernels/gemm, contract gemm.h): MXFP8 W8A8 and FP8 block
// W8A8 with fp32 scales (kGemmFp8e8 not built), the SwiGLU clamp of config.json (swiglu_limit 10) and GLM's switches
// for the library's schedules (patches.def P1014 / P1015 / P1101 / P1016 — every one keeps the bits).
#include "kernels/gemm/gemm_impl.cuh"
#include "model/patches.h"

namespace glm53f {

GemmModel gemm_model() {
  GemmModel m;
  m.glu_limit = 10.f;  // swiglu_limit (shared / dense SwiGLU; kernels/moe keeps its own for the experts)
  m.gluq_dec = patch::on(patch::gemm_gluq_dec);  // P1015
  m.pf_mx2 = patch::on(patch::gemm_pf_mx2);      // P1101
  m.pf_fb = patch::on(patch::gemm_pf_fb);        // P1014
  m.pf_fb2 = patch::on(patch::gemm_pf_fb2);      // P1016
  m.tune = patch::on(patch::tune);                // P900
  return m;
}

}  // namespace glm53f
