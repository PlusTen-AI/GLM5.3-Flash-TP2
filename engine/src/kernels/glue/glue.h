// glue.h — GLM-5.3-Flash step-assembly glue (model/): the DSA q_a / kv_a RMSNorms and the vocab-parallel embedding
// lookup. Each output row is one fixed chain of operations on its own input row (no cross-row reduction, no atomics):
// deterministic and batch-invariant.
//
// rms_pair (upstream vLLM 1b9e16f glm5next/common/attention.py: fused q_a_layernorm / kv_a_layernorm over the split of
//   the fused q_a ‖ kv_a output; layernorm_kernels.cu RMSNorm): per row and part (width n, weight w bf16):
//   s = Σ x² (fp32; lane l sums its 8-element vectors l, l + 32, … in order with fmaf, then the warp butterfly xor 16,
//   8, 4, 2, 1), r = rsqrtf(s / n + eps), y = bf16((x · r) · w) — fp32 statistics, one bf16 rounding.
// embed_half (VocabParallelEmbedding): e[m] = table[id − lo] for lo ≤ id < lo + rows, else 0 — this rank's partial,
//   summed by the bf16 all-reduce (one non-zero: exact).
#pragma once
#include "core/common.h"

namespace glm53f {

// x [M][ldx] bf16: part a = cols [0, na) → ya [M][lda] with wa; part b = cols [na, na + nb) → yb [M][ldb] with wb.
// na, nb multiples of 256 (8 a lane), ldx / lda / ldb multiples of 8. pdl (P4001 glue_pdl, the caller's choice): launched
// as a programmatic dependent (launch_dependents + griddepcontrol.wait at entry, then the same code: same bits).
void rms_pair(const bf16* x, long ldx, int M, int na, const bf16* wa, bf16* ya, long lda, int nb, const bf16* wb,
              bf16* yb, long ldb, float eps, cudaStream_t s, bool pdl = false);
// One RMSNorm over n columns (the same arithmetic as rms_pair's parts).
void rms_rows(const bf16* x, long ldx, int M, int n, const bf16* w, bf16* y, long ldy, float eps, cudaStream_t s);
// ids [M] (device) → e [M][H] bf16 (H % 8 == 0): table [rows][H] holds ids lo … lo + rows − 1.
void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s);

}  // namespace glm53f
