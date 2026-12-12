// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): GLM-5.3-Flash's hook on the common pass
// (kernels/lp/lp.h). The head is the one the step's head.lm op runs (layer.cc): lm_head MXFP8 W8A8 through
// kernels/gemm, dec kind, fp32 — a row's bits never depend on the rows beside it — over the final-norm rows HN_ every
// step writes for all its rows; this rank's vocabulary half.
#include "core/log.h"
#include "model/model.h"

namespace glm53f {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_)
    qlog::fail("lp", "rows %d … %zu of the last step's %d", row0, row0 + targets.size(), M_);
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    gemm(kGemmDec, GemmOut{&lm_, y, kVocabHalf, kEpiF32}, GemmAct{HN_ + size_t(r0) * kHidden, kHidden}, n, gws_[0], s);
  }, row0, targets, top, s_);
}

}  // namespace glm53f
