// dflash.h — the DFlash2 drafter of GLM-5.3-Flash on this rank (TP2): incoai/GLM-5.3-Flash-DFlash2 @6cc6c481 (bf16,
// 5 qwen3-style layers, sliding window 2048, non-causal; config.json dflash_config: block 8, mask token 154856,
// target_layer_ids 5 14 24 33 42, conv group 16 / kernel 2, selector rank 256 / top-k 16). Behaviour: upstream vLLM
// @1b9e16f — model_executor/models/qwen3_dflash.py (context K/V, the layers), qwen3_dflash2.py (two-tap dynamic convs,
// candidate selector), v1/worker/gpu/spec_decode/dflash/speculator.py (fill-in layout: the anchor row + N mask rows,
// drafts from the mask rows), dflash2/speculator.py (top-16 candidates, the selector walk). Its drafts only propose — the
// target verifies (core/spec, unchanged) — so its formats are ours (bf16 as stored; P3300 an NVFP4 copy of the layers).
//
// Context (every target row the sequence keeps, at its position p; models/glm5next common/model.py _aux_hidden_state):
//   a_l = bf16(mean_j R_j) of the mHC stream entering target layer id_l + 1 (ids 5 14 24 33 42; the target writes them
//         into its aux rows, model.cc / layer.cc)
//   c   = fc([a_0 ‖ … ‖ a_4])  (20480 → 4096)  ·  n = RMSNorm(c; hidden_norm)
//   per draft layer l: k = RoPE(RMSNorm_head(n · W_k,lᵀ; k_norm_l), p), v = n · W_v,lᵀ → the layer's ring at p
// Block (one forward per round): rows j = 0 … N at positions q.pos + j, ids [q.last, mask × N]; h = embed(ids);
//   per layer: x = RMSNorm(h + res) → conv_a (prepare) → q / k / v (+ head norms, RoPE) → k / v into the ring at the
//   rows' positions → attention over the ring, keys [p_j − 2047, q.pos + N] (non-causal, window 2048) → o_proj →
//   conv_a (finish) → RMSNorm(+ res) → conv_m (prepare) → SwiGLU MLP → conv_m (finish); out = RMSNorm(h + res; norm)
// Drafts: rows 1 … N → the target's lm_head (P801: its NVFP4 copy) → each row's top 16 (ids, logits) → selector:
//   hp = hidden_projection(out), S[t][p][c] = logit_c + Σ_r bf16(pred[prev_p]·hp)·succ[c] (prev of step 0: q.last) →
//   the walk: step t draws from row S[t][prev] over its 16 candidates (prev = the index drawn at t − 1; greedy: argmax).
//   A draw is sample_rows on a full-vocabulary row that is −inf off the candidates (the sequence's own temperature /
//   top-k / top-p / min-p, seed, counter = position | nonce << 32); those rows are the q rows core/spec accepts with.
//
// TP2: q / k / v by heads (16 q, 4 kv heads a rank; GQA 4), o_proj in-split → bf16 all-reduce; gate / up by
// intermediate (6144 a rank), down in-split → all-reduce; fc by output columns (2048 a rank) + a row all-gather of c
// (exact); norms, convs (kernel_projection 1024 × 4096), hidden_projection, codebooks replicated; embed vocab half →
// all-reduce (exact); lm_head vocab half → each half's top 16 (kernels/sample sample_cands) all-gathered → merged.
// The ring (Caches state kind "dfl", kRing positions × 2 KiB a layer a slot a rank: this rank's 4 kv heads) holds the
// last kRing positions; a prefix checkpoint copies it as a state blob.
//
// Drafts a round (DflOpt; the model's patches): the block makes all its drafts in one forward, so only the verify rows
// are chosen. P3303 dflash_rule (with P684): in a call of ≤ rule.solo sequences a sequence's drafts are cut by core/spec's
// stopping rule — draft j + 1 kept only while Π_{i ≤ j} qp_i ≥ th[j + 1], qp_i = the walk's own probability of the
// draft it took at step i (a sampled sequence: sample_rows' probability in the truncated row it drew from; a greedy
// one, with P809: the softmax of the walk row at temperature 1 at its argmax — kernels/sample greedy_conf_rows —
// against thg). The decision for a draft reads the drafts before it only (a stopping time of the walk: exact for
// drawn drafts, any length is exact for greedy ones). Drafts only propose: the target verifies every kept one.
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/program.h"  // PComm
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/gemm/gemm.h"

namespace glm53f {

constexpr int kDflMaxDraft = 12;  // drafts a round at most: a sequence verifies ≤ 13 rows (model.h kMaxSeqRows)
constexpr int kDflBlock = 8;      // the checkpoint's block_size (official: 7 drafts)
constexpr int kDflMask = 154856;  // dflash_config.mask_token_id
constexpr int kDflAux = 5;        // aux rows a target row ([5][4096] bf16)
inline bool dfl_aux_layer(int L) { return L == 5 || L == 14 || L == 24 || L == 33 || L == 42; }
inline int dfl_aux_index(int L) { return L == 5 ? 0 : L == 14 ? 1 : L == 24 ? 2 : L == 33 ? 3 : 4; }

struct DflCfg {
  int rank = 0, tp = 2;
  int slots = 4;
  int ndraft = 7;         // drafts a round now (≤ kDflMaxDraft; set_ndraft changes it)
  std::string dir;        // the drafter checkpoint (config.json, model.safetensors)
  int feed_rows = 512;    // context rows a pass
  bool head_nvfp4 = true; // draft logits from an NVFP4 copy of the lm_head half (P801's form) instead of the MXFP8 head
  bool w4 = false;        // P3300: the layers' linears also as NVFP4 copies, read when the block has ≤ 64 rows
};
struct DflShared {
  const bf16* embed = nullptr;        // this rank's embed_tokens rows [vocab_rows][4096]
  int vocab_off = 0, vocab_rows = 0, vocab = 154880;
  const GemmLin* lm_head = nullptr;   // this rank's lm_head half (MXFP8)
  const Weights* W = nullptr;         // the target's weights (the NVFP4 head copy is made from lm_head.weight)
  PComm* comm = nullptr;
  cudaStream_t s = nullptr;
};
// a sequence's new context rows: positions pos0 … pos0 + n − 1 at aux rows row … row + n − 1
struct DflRows {
  int slot = 0, pos0 = 0, n = 0, row = 0;
};

// how a draft() call cuts its drafts (above; the engine fills it from its patches)
struct DflOpt {
  const SpecRule* rule = nullptr;  // P3303: the stopping rule (null: every sequence keeps the block's N drafts)
  bool greedy = false;             // … for greedy sequences too (P809; false: a greedy sequence keeps all N)
  // per sequence the drafts it keeps (1 … N), chosen before drafting (P3310's lengths, a test's script) — in place of
  // the rule; only those drafts' q rows are copied
  const std::vector<int>* len = nullptr;
};

class Dflash {
 public:
  Dflash(const DflCfg& c, const DflShared& sh);
  ~Dflash();
  Dflash(const Dflash&) = delete;
  Dflash& operator=(const Dflash&) = delete;

  void declare(Caches& c);      // the ring kind (before Caches::ready)
  void upload();                // the checkpoint (any time before the first call)
  void bind(const Caches& c);   // after Caches::ready
  size_t weight_bytes() const;
  size_t work_bytes() const;

  // context rows of a target step (aux [rows][5][4096], same stream, before the next step overwrites them): only each
  // sequence's last kWin − 1 rows are stored (no later block reads further back)
  void feed(const bf16* aux, const std::vector<DflRows>& rows);
  // drafts at each sequence's anchor (q.last at q.pos): rows[b] (n = 0: none new) fed first, then the block forward,
  // candidates, selector walk. Writes q.drafts (ndraft(); opt.rule: 1 … ndraft()), q.qp (with opt.rule), q.conf
  // empty, spec.qd / spec.qs (temp > 0; a slot's q rows at spec's stride — spec.ndraft() ≥ ndraft()). seqs[b] ↔
  // rows[b] (same slot).
  void draft(const std::vector<SpecSeq*>& seqs, const bf16* aux, const std::vector<DflRows>& rows, Spec& spec,
             const DflOpt& opt = DflOpt{});
  void reset(int slot);          // the slot starts over (draw nonce)
  int ndraft() const;
  void set_ndraft(int n);        // 1 … kDflMaxDraft

  // ---- tests (the last draft() call, rank-local device buffers) ----------------------------------------------------
  const bf16* t_out() const;     // the block's final hidden rows [B·(N+1)][4096]
  const int* t_ids() const;      // merged candidates [B·N][16]
  const float* t_unary() const;  // their logits [B·N][16]
  const float* t_scores() const; // S [B·N][16][16]
  void t_head(bool nvfp4);       // switch the draft head (the NVFP4 copy must exist)
  void t_w4(bool on);            // switch the NVFP4 layer copies (must exist)
  double t_last_ms() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace glm53f
