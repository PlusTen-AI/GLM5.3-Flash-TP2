// mtp.h — the MTP drafter of GLM-5.3-Flash on this rank (TP2): checkpoint layer 45 (docs/model.md "MTP (layer 45)
// and the 5-draft chain"; upstream vLLM main @1b9e16f vllm/models/glm5next/common/mtp.py:88-186, nvidia/ops/
// fused_eh_norm.py:17-49). Its drafts only propose — the target verifies (core/spec) — so its formats are ours to pick
// (chosen by most accepted tokens per ms, 11-30); the math is upstream's. Per row (its position p = the hidden's position):
//   e  = embed(x_{p+1}), 0 at p = 0                                      (fused_eh_norm.py:39-41; the fork does not zero)
//   u  = [RMSNorm(e; enorm) ‖ RMSNorm(h_p; hnorm)] · W_ehᵀ   → bf16       (eh_proj bf16)
//   x  = RMSNorm(u; input_layernorm)
//   a  = DSA_45(x)   MLA (own latent cache) + indexer (own pooled keys) — o_proj partial → all-reduce
//   r  = bf16(a + u);  m = MoE_45(RMSNorm(r; post_attention_layernorm))  — routed W4A16 + shared, partial → all-reduce
//   g  = RMSNorm(bf16(m + r); shared_head.norm)                        → the next draft's hidden and the logits input
//   logits = lm_head(g)  (the target's, or a draft-only narrower copy: MtpCfg::head)
// h_p is the target's hidden: model.norm(mean_i R_i) after layer 44 (the final-norm output, the lm_head's input).
//
// Chain (upstream index sharing, index_share_for_mtp_iteration): step 0 runs over a sequence's new rows (prefill: the
// prompt rows; decode: the rows a round kept) at their target positions — every row writes the drafter's caches (latent
// row, indexer pool keys); the last row (position q.pos − 1, next token q.last) gives draft 1 and the token list its
// indexer selected. Draft k ≥ 1 feeds (d_k, g of the previous step) at position q.pos − 1 + k and attends that same
// list (tokens ≤ q.pos − 1: drafts 2 … 5 do not attend their own rows); their rows are not written (nothing reads them:
// the next round's step 0 rewrites positions from q.pos on before any query reaches them).
// Only each sequence's last step-0 row runs the rest of the layer (attention, MoE, head): the other rows' outputs are
// never read (Qwen Plus P3002) — the same values for the rows that matter (row-wise kernels).
//
// What the target gives (the model, model.cc):
//   · h: its final-norm rows of the step that produced them (prefill chunk / verify), bf16 [rows][ldh]: every row of the
//     step, not only the logit rows.
//   · per sequence the new rows (MtpRows): their slot, first position, count, first row in h (rows consecutive) and the
//     next tokens. After a prefill chunk: feed() (caches only; the prompt's last row, whose next token is the first
//     sampled one, is held here — its hidden copied — until the sequence's first draft()). After a round (SpecTarget
//     commit → draft): draft() with the kept rows of the verify (pos0 = p0, n = keep, row = the sequence's first verify
//     row, next = the verified tokens after each kept row but the last: ids[row + 1 … row + keep − 1]; the last row's
//     next token is q.last). A sequence with no new rows (n = 0) drafts from its held row (its first draft after the
//     prompt). A copy round's commit is the same.
//   · the shared pieces (MtpShared): this rank's embed_tokens rows (vocab-parallel half), the lm_head half, the PComm,
//     the stream. The caches: declare() before Caches::ready, bind() after; Caches::reserve of the target covers them
//     (the drafter writes positions < q.pos only), reset(slot) when the slot starts over (with Caches::reset), reset(slot,
//     q) when it takes over another slot's checkpoint at q (Caches::ckpt_share), rewind(slot, q) after a prefix checkpoint
//     restore (its row q − 1 keeps the earlier continuation's next token: draft quality only).
//   · core/spec's Spec built with ndraft ≥ MtpCfg::ndraft (spec.qs is [slots][Spec::ndraft()][vocab]: the q rows are
//     written at the round loop's stride — a second, longer drafter beside this one sizes it, patch 3301).
//   · the indexer pool (kernels/indexer): IdxCache addresses a slot's pages as slot · slot_pages · kIdxPage; core/cache
//     rounds a pooled paged kind's slot stride to whole pages, so the drafter's pool lives in the KV pool as the
//     target's 11 layers do (bind() fails on a stride that is not whole pages, as the target's idx_cache).
// What it gives core/spec: q.drafts (ndraft tokens), q.conf empty (no confidence head); for temp > 0 the drafts are
// drawn from the draft logits with the sequence's own temp / top_k / top_p / min_p (sample_rows, seed q.seed, counter =
// position | nonce << 32 — a per-slot draw count ≥ 1, so no draft reuses a target draw's or an earlier round's
// uniform), spec.qd[slot] = {prob, t, tp, mp, tk} and spec.qs[slot] = those fp32 logit rows (full vocabulary);
// temp 0: argmax drafts, qd[slot].prob = false. q.qp: each draft's own q probability (sample_rows' prob; 1 greedy).
// P684 spec_adapt on: in a call of ≤ spec.rule.solo sequences q.drafts holds the drafts spec.rule's stopping rule
// reached (1 … ndraft; greedy: rule.fixed), the chain cut where no sequence continues; larger calls: rule.fixed drafts. Every rank makes the same drafts (same logits rows after
// the gather). P809 spec_greedy on (with P684): a greedy sequence of such a call (not its first drafts after the
// prompt) stops by the rule as well — q.qp then holds each draft's argmax probability at temperature 1 (the rule's
// input, against rule.thg) instead of 1. The drafts themselves are the same tokens.
//
// TP2 (docs/model.md "TP2 placement"): q_a ‖ kv_a, norms, router, indexer replicated; eh_proj replicated or (MtpCfg::
// eh_split) by output columns + u all-gathered; q_b / kv_b by heads
// (32 a rank); o_proj in-split → all-reduce; experts + shared expert intermediate halved → one all-reduce; embed vocab
// half → all-reduce (exact); lm_head vocab half → the fp32 rows all-gathered. Indexer pools split by position (64-pool
// pages alternate, kernels/indexer) + candidate all-gather + idx_merge, as the target's layers. The latent cache is
// split by position as the target's (fp8_ds_mla rows, 528 B; a 256-token page on rank (t >> 8) & 1): all 64 heads over
// this rank's tokens, the partials exchanged and merged (mla_merge).
// Collectives per draft call (both ranks in the same order): step 0 — embed AR, [u AG], [indexer candidates AG], o AR,
// MoE AR, logits AG; each chained draft — embed AR, [u AG], o AR, MoE AR, logits AG ([…]: eh_split / long context).
//
// Formats here (MtpCfg): experts W4A16 as labelled (kernels/moe kW4A16: measured faster than W4A4 at M 1 / 4); q_a ‖
// kv_a, q_b, o, shared expert, indexer wq_b MXFP8 W8A8 (kernels/gemm, as the reference); indexer wk MXFP8 W8A16 and
// kpool gate bf16 (upstream: bf16 GEMMs), weights_proj dequantized exactly to bf16 (fp32 product in idx_weights);
// kv_b per MtpCfg::kvb_fp8; eh_proj bf16 (kernels/linear, P013 12-bit copy when on); head per MtpCfg::head.
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <vector>

#include "core/cache.h"
#include "core/program.h"  // PComm
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/gemm/gemm.h"

namespace glm53f {

constexpr int kMtpLayer = 45;      // checkpoint layer index (config num_hidden_layers)
constexpr int kMtpHidden = 4096;   // hidden_size
constexpr int kMtpMaxDraft = 8;    // drafts a round at most (official recipe 5)
constexpr int kMtpMaxRows = 128;   // step-0 rows of one draft call at most (Σ kept rows: ≤ 16 sequences × 8)

enum MtpHead : int {
  kMtpHeadTarget = 0,  // the target's lm_head half (MXFP8 W8A8, kernels/gemm)
  kMtpHeadNvfp4 = 1,   // a draft-only NVFP4 copy of it (kernels/linear lin_make_nvfp4; +0.17 GiB a rank)
};

struct MtpCfg {
  int rank = 0, tp = 2;         // this rank of the pair (the drafter is TP2 like the target)
  int slots = 16;               // sequence slots (the target's)
  long max_pos = 1 << 20;       // positions a slot holds (the target's context)
  int ndraft = 5;               // drafts a round (≤ kMtpMaxDraft; official recipe 5); Spec's ndraft
  int max_rows = kMtpMaxRows;   // step-0 rows a draft() call at most
  int feed_rows = 1024;         // feed(): rows a pass (longer calls run in passes; rows are independent)
  int head = kMtpHeadNvfp4;     // draft logits
  bool kvb_fp8 = true;          // kv_b (W_UK / W_UV) read as the checkpoint's MXFP8 (kernels/dhead absorb8 / vup8, 8 MiB a
                                // rank) instead of its exact bf16 copy through kernels/mla (16 MiB)
  bool eh_split = true;         // eh_proj by output columns (2048 a rank) + a row all-gather of u instead of replicated
                                // (half its bytes a step; the same products, lossless)
  bool t_all = false;           // tests: upload every variant (both kv_b forms, the NVFP4 head, both eh forms)
  bool graphs = true;           // draft(): one CUDA graph per (B, rows, ndraft, context bucket, patches) — GraphCache
  size_t graph_cap = 64;        // graphs kept (least recently used out)
};

// What the target lends (owned by the model; valid while the drafter lives).
struct MtpShared {
  const bf16* embed = nullptr;       // this rank's embed_tokens rows [vocab_rows][4096] bf16
  int vocab_off = 0, vocab_rows = 0;  // first id of those rows, how many (77,440)
  int vocab = 154880;                // full vocabulary (logit rows after the gather)
  const GemmLin* lm_head = nullptr;  // this rank's lm_head half (MXFP8 W8A8, rows vocab_off …)
  PComm* comm = nullptr;             // collectives (rank / world from MtpCfg; a one-GPU stand-in in tests)
  cudaStream_t s = nullptr;          // the stream every call runs on (the target's main stream)
};

// One sequence's new rows: positions pos0 … pos0 + n − 1, their hidden at h rows row … row + n − 1.
// next: the token after each row (host). feed(): n tokens, the last may be −1 (not known yet: that row is held);
// draft(): n − 1 tokens (the last row's is q.last), or n = 0 (the held row).
struct MtpRows {
  int slot = 0, pos0 = 0, n = 0, row = 0;
  std::vector<int> next;
};

class Mtp {
 public:
  Mtp(const MtpCfg& c, const MtpShared& sh);
  ~Mtp();
  Mtp(const Mtp&) = delete;
  Mtp& operator=(const Mtp&) = delete;

  // ---- load ------------------------------------------------------------------------------------------------------
  // the drafter's cache kinds (before Caches::ready): latent rows (1 KiB a token, replicated), indexer pooled keys
  // (132 B per 4 tokens, 64-pool pages split by rank), the indexer ring (state, 8 KiB a slot), its workspaces
  void declare(Caches& c);
  void upload(const Weights& W);  // layer 45 (+ the draft head copy); any time before the first call
  void bind(const Caches& c);     // after Caches::ready: the cache views
  size_t weight_bytes() const;    // device bytes of the drafter's own weights (+ head copy)
  size_t work_bytes() const;      // its activation / logit buffers

  // ---- per step ------------------------------------------------------------------------------------------------
  // After a prefill chunk (same stream, before h is overwritten): the drafter's caches for these rows. prefill: the
  // target step's kind (true for a prompt chunk; the kernels' prefill kind above 128 rows).
  void feed(const bf16* h, long ldh, const std::vector<MtpRows>& rows, bool prefill = true);
  // The drafts of every sequence at its anchor (q.last at q.pos): step 0 over rows[b] (or its held row), then the
  // chain. Writes q.drafts (q.conf cleared) and, temp > 0, spec.qd / spec.qs. seqs[b] ↔ rows[b] (same slot).
  // ke > 0: the whole chain to ke drafts (≤ the init count) in one program for every sequence, whatever P684 would do
  // (a count chosen before drafting: model/dfl_pick.cc P3310, a test's script)
  void draft(const std::vector<SpecSeq*>& seqs, const bf16* h, long ldh, const std::vector<MtpRows>& rows, Spec& spec,
             int ke = 0);
  // The slot starts over (with Caches::reset): held row dropped, draw nonce back to 0, positions forgotten — or, q > 0,
  // takes over another slot's checkpoint at q (Caches::ckpt_share: the drafter's rows below q are the holder's).
  void reset(int slot, long q = 0);
  // A prefix checkpoint restored the slot to history q: the drafter's rows ≥ q are gone (a held row is dropped).
  void rewind(int slot, long q);

  // ---- tests -----------------------------------------------------------------------------------------------------
  // The last draft() call's device buffers: per step k < ndraft the full logit rows [B][vocab] fp32 and g [B][4096]
  // (step k's output hidden).
  const float* t_logits(int k) const;
  const bf16* t_g(int k) const;
  void t_eager(bool on);  // force eager draft() (no graph) — the pair test drives two ranks on one GPU
  void t_head(int head);  // switch the draft head (kMtpHeadNvfp4 needs the copy: MtpCfg::head or t_all at upload)
  void t_kvb(bool fp8);   // switch the kv_b form (the other needs MtpCfg::t_all)
  void t_eh(bool split);  // switch the eh_proj form (the other needs MtpCfg::t_all)
  void t_nd(int n);       // run only the first n steps of the chain (n ≤ ndraft; the later drafts are stale)
  double t_last_ms() const;  // wall ms of the last draft() (events on the stream, includes the D2H of the drafts)

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace glm53f
