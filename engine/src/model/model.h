// model.h — GLM-5.3-Flash on this rank (TP2, one GB10 each), the target model on the frame (core/program + core/cache).
// Math: docs/model.md (upstream vLLM main @1b9e16f glm5next behaviour, the checkpoint's formats with native MMA). Load:
// tools/tensor_table.py + model/load_plan.md. This file: the engine's API; layer.h: the per-layer weights and the op
// table; weights_glm.cc: loading; model.cc: the step, caches, speculative target.
//
// The forward (per step, rows m < M of B sequences; layer kinds KDA (all but 3, 7, …, 43) / DSA (3, 7, …, 43), dense
// FFN 0–2 / MoE 3–44):
//   pre    embed (vocab half, + bf16 all-reduce: exact) → mHC pre_embed (layer 0's attention mixer: R = [e, e, e, e])
//   KDA    q‖k‖v (MXFP8 W8A8, this rank's 32 heads), b / f_a→f_b / g_a→g_b (bf16) → KDA core (fp32 state; decode:
//          recurrent, verify: recorded rows, prefill: chunk 16) → o_proj (MXFP8, input half) → all-reduce #1
//   DSA    q_a‖kv_a (FP8 block W8A8, replicated) → q_a / kv_a RMSNorm → q_b (FP8 block, 32 heads) · indexer (wq_b, wk,
//          gate bf16 replicated; weights fp32; query FWHT + e4m3; pooled keys into this rank's 64-pool pages; this
//          rank's top-512 → 4 KiB a row all-gathered → exact merge = the replicated selection) · latent row → cache ·
//          absorb (W_UK) → sparse MLA over the row's ≤ 2051 tokens → v-up (W_UV) → o_proj (FP8 block, input half) →
//          all-reduce #1
//   mHC    post of the sublayer + pre of the next one (one kernel), fp32 mixer; decode-kind steps mix from the
//          unrounded post sum, prefill chunks from bf16 R' (docs/model.md)
//   FFN    dense 0–2: gate‖up (MXFP8, inter half) + SwiGLU(clamp 10) quantized for down (MXFP8) → all-reduce #2;
//          MoE: shared gate‖up (FP8 block) + SwiGLU quantized → shared down → routed experts (NVFP4 W4A4, router fp32,
//          sigmoid + bias top-8, renorm × 2.5) joined as bf16(routed + shared) → all-reduce #2
//   head   last post + mean of the 4 streams → final RMSNorm (h, the drafter's hidden) → lm_head (MXFP8, vocab half,
//          fp32 logits) of the logit rows → all-gather → [R][154,880] fp32 on both ranks
// All-reduces bf16 (a two-rank sum is order-free). Every kernel is deterministic and batch-invariant; a step's kind
// (decode / verify / draft source vs prefill chunk) is the caller's flag, never inferred from M.
#pragma once
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/gemm/gemm.h"
#include "kernels/indexer/indexer.h"
#include "kernels/kda/kda.h"
#include "kernels/lp/lp.h"
#include "kernels/mla/mla.h"
#include "kernels/moe/moe.h"
#include "model/dflash.h"
#include "model/mtp.h"

namespace glm53f {

// ---- MODEL constants (config.json text_config; checked at load) --------------------------------------------------
constexpr int kHidden = 4096;
constexpr int kLayers = 45;             // decoder layers (+ the MTP layer 45, model/mtp)
constexpr int kVocab = 154880, kVocabHalf = kVocab / 2;
constexpr int kKdaLayers = 34, kDsaLayers = 11;
constexpr float kNormEps = 1e-5f;       // rms_norm_eps
// rows of one sequence in a verify step: within the KDA records (16) and what the indexer's ring lets a step roll back
// — 16 positions less the 3 earlier members an open pool may still need (kernels/indexer/indexer.h IdxSeq: n ≤ 13).
// A longer verify whose rows are not all kept overwrites those members' keys; the pool is then pooled from a rejected
// row's key once it completes — a wrong pooled key, which shows once the context passes 2,048 tokens and the indexer
// selects (found 12-12: a 16-row copy round that kept one row)
constexpr int kMaxSeqRows = std::min(kKdaRecRows, kIdxRing - (kIdxPool - 1));
static_assert(kMaxSeqRows == 13, "server/model.py VERIFY_ROWS and serve.model.toml copy_rows name this value");
static_assert(kDflMaxDraft + 1 <= kMaxSeqRows, "model/dflash.h: a block's drafts + 1 verify rows within kMaxSeqRows");
constexpr int kDecMaxRows = 128;        // a decode-kind step's rows (kernels' kDec limit)
constexpr int kMaxLanes = 16;
inline bool is_dsa(int L) { return L < kLayers && L % 4 == 3; }
inline int dsa_index(int L) { return L / 4; }        // 3 → 0 … 43 → 10
inline int kda_index(int L) { return L - (L + 1) / 4; }                    // 0 → 0 … 44 → 33
inline bool is_dense(int L) { return L < 3; }

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0;
  std::string head_ip;
  int port = 29611;
  int slots = 4;          // sequences with resident caches
  long ctx = 32768;       // positions a slot holds at most
  int max_rows = 8192;    // rows a step (the prefill chunk)
  int logit_rows = 64;    // rows a step may return logits for (decode / verify)
  bool mtp = false;       // make the drafter (its caches are declared with the target's)
  int ndraft = 5;         // drafts a round
  int drafter = 1;        // which: kDraftMtp (model/mtp), kDraftDflash (model/dflash), kDraftBoth (tests: use_drafter)
  std::string draft_dir;  // the DFlash2 checkpoint (empty: G53_DFLASH_DIR, else <model_dir>/../GLM-5.3-Flash-DFlash2)
  // patch 3301 dflash2 (the binding sets it with drafter kDraftBoth): the block drafter beside the MTP, one drafter a
  // sequence a round (model/dfl_pick.cc). ndraft is then the round loop's most drafts; the MTP drafts mtp_ndraft
  // (0: min(ndraft, kMtpDrafts)), the block its 7
  bool pick = false;
  int mtp_ndraft = 0;
};
constexpr int kDraftMtp = 1, kDraftDflash = 2, kDraftBoth = 3;
constexpr int kMtpDrafts = 5;   // the MTP's drafts a round beside the block drafter (the official recipe's count)
constexpr int kDflPend = 256;   // P3301: block-drafter context rows kept aside a slot at most (then written)

// P3309 pick_every (model/dfl_pick.cc): the drafter of each sequence at every temperature and round size — per slot,
// by drafter, decayed windows of its own rounds (rounds, emitted tokens, verify rows: 7/8 a round of that drafter), the
// drafter the last round decision gave it, and its probes of the other one. The round decision (Engine::pick_round)
// reads the windows. Host doubles from the rounds' own counts: the same on both ranks.
struct PickN {
  int probe = 4, period = 32, period_max = 128, up = 2;
  double margin = 0.05;
  struct Slot {
    int cur = 0, probing = -1, left = 0, since = 0, per = 32, full_run = 0, last_early = 0;
    bool judge = false;  // judge: a probe just ended — its outcome read at the next decision
    double wn[2] = {0, 0}, wt[2] = {0, 0}, wr[2] = {0, 0};
    long rounds[2] = {0, 0}, probes = 0, takeovers = 0;
  };
  std::vector<Slot> s;
  void init(int slots) { s.assign(size_t(slots), Slot{}); }
  void reset(int slot);
  // a round of the slot drafted by d: emitted tokens, verify rows, full = d's whole chain verified and accepted
  void round(int slot, int d, int emitted, int rows, bool full);
};

struct LayerW;  // layer.h

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // One step. ids / pos [M] (positions consecutive per sequence, the first at the slot's history), slot [B],
  // seq_start [B + 1] (host). prefill: the step's kind (a prompt chunk) — false for decode-kind rows (decode, a draft
  // source, verify). verify (decode kind, ≤ kMaxSeqRows 13 rows a sequence): the KDA states record the rows instead of advancing
  // (commit() keeps a prefix). Logit rows: every row (all_logits, M ≤ logit_rows), else `rows` (step rows, any order)
  // if not empty, else the last row of each sequence. Returns device fp32 [R][kVocab] on both ranks (valid until the
  // next step).
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows, bool prefill,
                    bool verify = false);
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return LOG_; }  // the last step's logit rows (device fp32 [R][kVocab])
  // the last verify step: keep[b] of its rows of sequence b (≥ 1) — histories and the KDA records (core/cache.h)
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  void reset(int slot);  // a new sequence in the slot
  long history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, long n);  // tests: rewind the positions (positional caches are rewritten)
  // the round loop's target (core/spec.h): reserve / verify / commit; draft = the drafter's (model/mtp) when attached
  SpecTarget target();
  // the first drafts after a prompt (spec_begin): from each slot's held last prompt row (MtpRows n = 0)
  void draft_held(const std::vector<SpecSeq*>& q);
  // P146 prefix checkpoints (core/cache.h; the drafter's caches are kinds of the same Caches) in n buffers all slots
  // share: save the slot's state at its history into buffer id; restore → the slot's history (the drafter rewound; −1:
  // no chunks for the copies, nothing changed); share: an emptied slot dst continues from another slot's checkpoint
  // (the caches below it mapped again) → its history, −1 as restore
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id);
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id) { cache_->ckpt_drop(id); }
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  // the binding (a LAST step split by kernels, docs/iface.md §1.3): the step's logit rows [R][kVocab] given whole
  // (device fp32, R ≤ logit_rows) — what step_logits() / logit_rows_last() return until the next step
  void put_logits(const float* rows, int R);

  // ---- the drafter (model/mtp.h): what it reads from the target ---------------------------------------------------
  // h = the final-norm rows of the last step [M][4096] bf16 (every row of the step); after a prefill / plain step the
  // engine feeds the drafter the step's rows (MtpRows: slot, pos0, n, row, next tokens — the last row's next is the
  // caller's `next` or −1, held by the drafter); after a verify's commit the kept rows go to the next draft() call.
  // The shared pieces (MtpShared): the embed half, the lm_head half, the PComm, the stream; the caches via declare /
  // bind. draft_init() makes the drafter (server/model.py DRAFTS > 0; after load).
  const bf16* hidden() const { return HN_; }
  Mtp* mtp() { return mtp_; }
  // the DFlash2 drafter (model/dflash.h): the target's aux rows of the last step [M][5][4096] (the mHC stream entering
  // layers 6 15 25 34 43, mean of the 4 streams — layer.cc's dfl.aux ops), fed to its context after plain / prefill
  // steps and with the kept rows of a verify at draft(); which drafter drafts (kDraftBoth: tests switch)
  Dflash* dflash() { return dfl_; }
  const bf16* aux() const { return aux_; }
  int drafter() const { return active_; }
  void use_drafter(int d);
  // ---- patches 3301 dflash2 / 3302 draft_pick (model/dfl_pick.cc): both drafters, one a sequence a round -----------
  bool both() const { return both_; }
  int max_drafts() const;      // drafts a round at most over the loaded drafters (core/spec's stride, the logit rows)
  // tests: −1 the chooser (P3302; off: every sequence the MTP), 0 every sequence the MTP (the block drafter's context
  // not kept), 1 every sequence DFlash2 (the MTP's caches not kept) — set between replies (a slot's reset)
  void dfl_force(int f);
  // a new reply in the slot: the chooser starts over. greedy: the reply decodes at temperature 0 — the chooser's
  // sequences of the base chooser (P3302; a sampled one with P3309 pick_every)
  void pick_begin(int slot, bool greedy);
  // decode.copy_shared (the binding's spec_round_copy): the slot's next round verifies a copy, not its drafter's drafts —
  // not the chooser's round (its book and the counters skip it; nothing without both drafters)
  void copy_round(int slot);
  std::vector<std::pair<const char*, double>> pick_stats(bool reset);  // sequence-rounds, rows, tokens by drafter, …
  // tests: one slot on one drafter (−1 the chooser, 0 the MTP, 1 DFlash2), between replies
  void dfl_force_slot(int slot, int f);
  // tests (P3309): the slot's next draft calls take these drafters and draft counts in order (the chooser and the
  // lengths set aside: a replay of another run's trace); pick_trace: the (drafter, drafts) of the slot's draft calls
  // since its reply began
  void pick_script(int slot, const std::vector<int>& d, const std::vector<int>& n);
  std::vector<std::pair<int, int>> pick_trace(int slot) const;
  DflOpt dfl_opt() const;      // patch 3303 dflash_rule for a draft() call
  SpecRule& dfl_rule() { return dfl_rule_; }
  Spec* spec = nullptr;  // the round loop the drafter writes q rows into (the binding's)
  std::function<void(const std::vector<SpecSeq*>&)> draft;  // SpecTarget::draft without the drafter (a test's)
  const std::vector<int>& last_ids() const { return ids_; }
  const std::vector<int>& last_pos() const { return pos_; }
  const std::vector<int>& last_seq_start() const { return ss_; }
  const Weights& weights() const { return *w_; }
  Comm& comm() { return *comm_; }
  PComm& pcomm() { return *pc_; }
  cudaStream_t stream() const { return s_; }
  Caches& caches() { return *cache_; }
  MlaCache mla_cache(int dsa_layer) const;   // the layer's latent cache view (kernels/mla)
  IdxCache idx_cache(int dsa_layer) const;   // the layer's indexer cache view (kernels/indexer)
  int rank() const { return c_.rank; }
  const EngineCfg& cfg() const { return c_; }
  // the tokens after each sequence's last row of the next step (optional: −1 / not given = not known yet — the drafter
  // holds the row, and the slot's next plain / prefill step writes it with its own first token) — consumed by step()
  std::vector<int> next_after;
  // the iface kind of the next step's rows (core/iface.h kPrompt … kVerify; −1 = not given: a prefill step's rows are
  // prompt rows, others are not) — set by the binding, consumed by step(). P4004 moe_dec_a16 runs the decoder experts
  // W4A16 for every step whose rows are not prompt rows (kPrompt / kLast keep W4A4, whatever kernels the step uses).
  int next_kind = -1;
  // P4006 fill_nologits: the next step has no logit rows (the binding's fill — iface: a step without logits); its
  // head.lm (the lm_head over each sequence's last row and the rows' all-gather) does not run. Consumed by step().
  bool no_logits = false;
  // vision hook (model/vision.h, agent vision): the next step's rows whose input embedding is given instead of the token
  // embedding (a prompt chunk's image / video rows). rows: step rows (0 ≤ r < M), emb: device bf16 [rows][4096] on the
  // rank that holds the tower, nullptr on the other (its partial is zero: the bf16 all-reduce gives the rows exactly).
  // The next step() only (a prompt step, not a verify: it runs eager or in lanes, never as the decode path's graph).
  void set_input_embeds(const std::vector<int>& rows, const bf16* emb);
  void embed_given(const PCtx& c);  // (layer.cc's embed op, after the token lookup)

  // ---- tests ------------------------------------------------------------------------------------------------------
  // taps (eager steps only): per layer residual / mixer / sublayer inputs and outputs, routing, final hidden
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const void*, std::vector<long>>>> taps() const;  // name → (dev, shape)
  std::string plan_info(bool full) const { return info_ + (full ? "\n" + desc_ : std::string()); }
  std::string table() const { return prog_.table(); }
  // P125: the pool after the warm-up (free memory less reserve_gib) — chunks
  size_t kv_pool_init(double reserve_gib, double max_gib);
  std::array<float, 2> mem_free_gib();  // [rank 0, rank 1] MemAvailable GiB (a collective: both ranks call it)
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }          // chunks only this slot maps
  size_t kv_shared(long q) const { return cache_->share_maps(q); }     // chunks a share at q maps from the holder
  size_t kv_copies(long q) const { return cache_->share_copies(q); }   // chunks it copies
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head (lm_head as the step's head.lm op runs it, over the final-norm rows)
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);

  // the op table (layer.cc) needs these
  struct Bufs;

 private:
  friend struct Ops;
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  int k_mla_ = -1, k_idx_ = -1, k_ring_ = -1, k_kda_ = -1, k_idxws_ = -1;
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  std::vector<std::unique_ptr<LayerW>> L_;
  Mtp* mtp_ = nullptr;          // (owned; only when model/mtp.cc is in the build)
  Dflash* dfl_ = nullptr;       // (owned)
  bf16* aux_ = nullptr;         // [max_rows][5][4096] (with dfl_)
  int b_aux_ = -1;              // its program buffer
  int active_ = 0;              // the drafter that drafts: kDraftMtp / kDraftDflash (0: none)
  // P3301 (model/dfl_pick.cc; both_ false: none of it is touched)
  bool both_ = false;           // the MTP and DFlash2 loaded, one drafter a sequence a round
  int dforce_ = -1;             // dfl_force
  std::unique_ptr<SpecPick> pick_;   // P3302 (null: off)
  SpecRule dfl_rule_;           // P3303's thresholds for the block drafter (dfl_opt)
  std::vector<char> pick_ok_;   // per slot: its reply is the chooser's (pick_begin)
  std::vector<int> dby_;        // per slot, the drafts in hand: −1 none, else bit 0 DFlash2, bit 1 forced
  std::vector<long> dfl_end_;   // per slot: the block drafter's context rows are written (or kept aside) below this
  std::vector<long> dfl_gap_;   // per slot: … but may be missing below this position (rounds it was not kept in); 0 none
  std::map<int, long> ckpt_gap_;     // a prefix checkpoint's dfl_gap_
  bf16* paux_ = nullptr;        // context rows kept aside [slots][kDflPend][5][4096] (a slot's at consecutive positions)
  std::vector<int> pend_pos0_, pend_n_;  // per slot: the first position and count of its rows kept aside
  bool vcopy_ = false;          // the last verify was a copy round's
  double dcnt_[10] = {};        // sequence-rounds, rows, tokens by drafter (MTP, DFlash2); P3310: shared rounds by drafter
  long pk_base_[2] = {0, 0};
  int mtp_nd_ = 0;              // the MTP's drafts a round
  // P3309 / P3310 (model/dfl_pick.cc)
  std::unique_ptr<PickN> pickn_;
  std::vector<int> dfs_;        // per slot: tests' drafter (−1 none)
  std::vector<double> mavg_;    // per slot: the MTP drafts its rule keeps (decayed mean; one more where it went on)
  std::vector<std::vector<std::pair<int, int>>> pscript_, ptrace_;  // per slot: tests' replay script, the trace
  std::vector<size_t> pscript_at_;
  void both_init();
  void dfl_rule_init();
  void draft_both(const std::vector<SpecSeq*>& q);
  void commit_both(const std::vector<SpecSeq*>& q, const std::vector<int>& n, const std::vector<int>& keep);
  void both_kept();             // step(): the last verify's kept rows no draft took, for the block drafter's context
  void dfl_keep(const MtpRows& r, int B);   // an MTP round's kept rows for it: kept aside, or a gap
  void pend_add(int slot, int pos0, int n, int row);  // aux_ rows [row, row + n) at pos0 … kept aside for the slot
  void pend_flush(int slot);    // the slot's rows kept aside → the block drafter's context
  void pend_flush();            // every slot's
  void pend_drop(int slot);
  bool every_on() const;        // P3309 in effect
  // P3309: the round's drafters for the sequences whose dv[b] < 0 (the others given) — the round decision
  void pick_round(const std::vector<SpecSeq*>& q, std::vector<int>& dv, const std::vector<char>& ready);
  std::vector<MtpRows> mrows_;
  bool mrows_open_ = false;     // mrows_ (the last commit's kept rows) not taken by a draft() yet: the next step feeds them
  // per slot the last row of its last plain / prefill step whose next token was not known (its hidden copy, position;
  // −1 none): the slot's next such step writes it into the drafter with that step's first token
  bf16* hold_ = nullptr;
  std::vector<long> hold_pos_;  // the kept rows of the last commit (the next draft())
  // globals
  bf16* emb_ = nullptr;      // [kVocabHalf][4096]
  bf16* norm_w_ = nullptr;   // model.norm (bf16 RN of the stored F32)
  GemmLin lm_;
  // workspaces
  GemmWs gws_[4];
  moe::MoeScratch* msc_ = nullptr;
  void* mla_ws_ = nullptr;
  void* idx_ws_ = nullptr;
  size_t idx_ws_bytes_ = 0;
  // activations [max_rows][…] (Bufs in layer.h)
  std::unique_ptr<Bufs> b_;
  bf16* HN_ = nullptr;
  float* LOG_ = nullptr;
  std::unique_ptr<Lp> lp_;   // prompt_lp's pass (made at its first call)
  // the step's device inputs (StepInputs blocks)
  int *d_ids_ = nullptr, *d_pos_ = nullptr, *d_rslot_ = nullptr, *d_ss_ = nullptr, *d_lr_ = nullptr, *d_npend_ = nullptr;
  int* d_lss_ = nullptr;            // [kMaxLanes][2] lane seq_start {0, n}
  IdxSeq *d_iseq_ = nullptr, *d_liseq_ = nullptr;  // [slots] / [kMaxLanes]
  KdaState** d_kst_ = nullptr;      // [kKdaLayers][slots]: &tbl[layer][slot of sequence b]
  KdaRec** d_krec_ = nullptr;
  KdaState* d_kst_tbl_ = nullptr;   // [kKdaLayers][slots] fixed
  KdaRec* d_krec_tbl_ = nullptr;
  // flush (kda_commit of pending verify rows): [kKdaLayers · B] pointers, [B] counts
  KdaState** d_fst_ = nullptr;
  KdaRec** d_frec_ = nullptr;
  int* d_fn_ = nullptr;
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0, maxpos_ = 0;
  int* d_vrows_ = nullptr;          // vision hook: the given rows (device [max_rows]), their count, the embeddings
  int nv_ = 0;
  const bf16* vemb_ = nullptr;
  std::vector<int> vrows_;
  bool prefill_ = false, verify_ = false;
  bool a16_ = false;  // P4004: this step's decoder experts W4A16 (moe::kDecA16; its rows are not prompt rows)
  std::vector<int> ids_, pos_, slot_, ss_, rslot_, lr_, npend_;
  std::vector<IdxSeq> iseq_, liseq_;
  std::vector<int> lss_;
  std::vector<int> lane_maxpos_;
  std::vector<long> hist_;
  std::vector<int> vslots_, vp0_, vn_;  // the last verify step's sequences (commit)
  std::string info_, desc_;
  // taps
  bool taps_on_ = false;
  struct Tap {
    void* d = nullptr;
    size_t row = 0, cap = 0;
    std::vector<long> shape;  // per row
  };
  std::map<std::string, Tap> taps_;
  int tap_rows_ = 0;

  void load();                              // weights_glm.cc
  void build_program();                     // layer.cc
  void alloc_buffers();
  void flush_kda(const std::vector<int>& slots);  // pending verify rows into the states (kda_commit)
  void drop_mrows(int slot);                      // the slot's open kept rows are void (its positions changed)
  void upload_step();
  void run_step();
 public:
  // (layer.cc's op lambdas)
  void tap(const char* name, int layer, const void* src, size_t row_bytes, std::vector<long> shape, int r0, int n,
           cudaStream_t s);
  bool tapping(const PCtx& c) const { return taps_on_ && c.lane < 0 && c.sid == 0; }
};

}  // namespace glm53f
