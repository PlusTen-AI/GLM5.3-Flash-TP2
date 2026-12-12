// dfl_pick.cc — the engine's side of two drafters (patches 3301 dflash2, 3302 draft_pick; 3303 dflash_rule through
// dfl_opt): the DFlash2 block drafter (model/dflash.h) loaded beside the MTP layer (model/mtp.h),
// one drafter a sequence a round, the chooser's accounting. model.cc holds the call sites only; nothing here runs
// while both_ is false (patch 3301 off, or the drafter's files missing).
//   who drafts   a round of one sequence (≤ spec.rule.solo) of a greedy reply (temperature 0): core/spec SpecPick's
//                choice for the slot (P3302; off: the MTP) — the default is the MTP, the block drafter is probed and
//                takes over where it emits more tokens per table ms. Rounds of more sequences, and sampled replies
//                (unless P3305 draft_pick_sampled): always the MTP, as before — their rounds are not touched (the
//                block drafter's context is not kept for them either). dfl_force (tests): every sequence on one
//                drafter.
//   kept current the drafter that does not draft a round still gets the round's kept rows, so the other can take the
//                sequence at any round:
//                · the MTP's caches: fed with a DFlash2 round's kept rows (their hidden rows + next tokens; the last
//                  row's next token is the sequence's `last`) before the block is drafted;
//                · the block drafter's context: an MTP round's kept aux rows are copied aside (paux_, ≤ kDflPend rows of
//                  one slot at consecutive positions — a device copy of 40 KiB a row instead of the two context GEMMs)
//                  and written when the block drafter next drafts that slot, when the rows are full, before a prefix
//                  checkpoint is saved, or when another slot's rows come. Rounds of more sequences keep none (c = 4 as
//                  before): the slot's context then has a gap (dfl_gap_) and the block drafter is not chosen for it
//                  until its whole window (dfl::kWin − 1 positions) was written again.
//   chooser      SpecTarget::commit → SpecPick::round with the round's table ms for the sequence (constants below: no
//                clock, so both ranks and every replay choose alike); copy rounds and forced rounds are not its rounds.
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/step.h"  // parse_list
#include "kernels/dflash/dflash.h"
#include "model/model.h"
#include "model/patches.h"

namespace glm53f {

namespace {
// Table ms of a one-sequence round — the chooser's costs (constants: no clock). Verify by rows: 1 and 2 rows measured
// 12-02 (35.6 / 44.0 ms), then 6.0 ms a row — the 12-12 rounds' means at 3.3 / 4.8 / 5.3 / 7.2 / 8.0 rows a round:
// 52.2 / 59.7 / 65.7 / 76.1 / 80.1 ms (results/runs/2026-12-12-glm53f-greedy/raw/run1.txt, dfl/raw/runA.txt). The
// MTP's chain: 0.15 + 1.65 ms a draft (run1.txt). A DFlash2 block with P3300: 3.8 ms (runA.txt: 3.71 … 3.91), + the
// MTP's caches of the kept rows (est. 0.6)
constexpr double kV1[16] = {35.6, 44.0, 50.0, 56.0, 62.0, 68.0, 74.0, 80.0,
                            86.0, 92.0, 98.0, 104.0, 110.0, 116.0, 122.0, 128.0};
constexpr double kMtpA = 0.15, kMtpB = 1.65;
constexpr double kDflBlockMs = 3.8, kDflFeedMs = 0.6;
// P3303's thresholds th[2 …] for the block drafter (core/spec.h's formula: th_j = θ / r_j, θ = λ · ΔT / 1000): λ =
// 52.3 tok/s (the default's three RigMark contents pooled, 12-12 run1.txt), ΔT = 6.2 ms (one more verify row: the
// block is one forward whatever is kept) → θ = 0.324; r_j = a_j / a_{j−1} of the block drafter's own greedy rates with
// all 7 verified (12-12, dfl/raw/runA.txt arm dfl7, the three contents' 2,822 rounds: a_1 … a_7 = .753 .547 .420 .338
// .285 .238 .202 → r_2 … r_7 = .727 .767 .806 .841 .837 .850). The rule arms of that run ran with these values.
// G53_DFL_TH / G53_DFL_THG = "t2,t3,…" override (sampled / greedy sequences; both ranks read the env)
constexpr float kDflTh[kSpecRuleMax + 1] = {0.f,  0.f,  .45f, .42f, .40f, .39f, .39f, .38f, .38f,
                                            .38f, .38f, .38f, .38f, .38f, .38f, .38f, .38f};
}  // namespace

// the block drafter's stopping rule (P3303), whenever it is loaded
void Engine::dfl_rule_init() {
  dfl_rule_ = SpecRule{};
  dfl_rule_.solo = 1, dfl_rule_.fixed = dfl_->ndraft();
  for (int j = 0; j <= kSpecRuleMax; j++) dfl_rule_.th[j] = dfl_rule_.thg[j] = kDflTh[j];
  auto take = [](const char* e, float* th) {  // (core/spec.cc rule_env's form)
    if (!e || !*e) return;
    double t[kSpecRuleMax - 1];
    for (int i = 0; i < kSpecRuleMax - 1; i++) t[i] = th[i + 2];
    parse_list(e, t, kSpecRuleMax - 1);
    for (int i = 0; i < kSpecRuleMax - 1; i++) th[i + 2] = float(t[i]);
  };
  take(std::getenv("G53_DFL_TH"), dfl_rule_.th);
  take(std::getenv("G53_DFL_THG"), dfl_rule_.thg);
}

void Engine::both_init() {
  const int S = c_.slots;
  dby_.assign(size_t(S), -1);
  pick_ok_.assign(size_t(S), 0);
  dfl_end_.assign(size_t(S), 0), dfl_gap_.assign(size_t(S), 0);
  const size_t pb = size_t(kDflPend) * kDflAux * kHidden * sizeof(bf16);
  CUDA_CHECK(cudaMalloc(&paux_, pb));
  CUDA_CHECK(cudaMemset(paux_, 0, pb));
  if (patch::on(patch::draft_pick)) {
    pick_ = std::make_unique<SpecPick>();
    pick_->init(S);
  }
  qlog::info("dflash", "rank %d · two drafters (patch dflash2): the MTP %d drafts · DFlash2 %d (%s) · %s · weights %.2f "
             "GiB · work %.2f GiB · rings %.1f MiB a slot · aux rows %.2f GiB · rows kept aside %.3f GiB", c_.rank,
             mtp_nd_, dfl_->ndraft(),
             patch::on(patch::dflash_rule) ? "the stopping rule" : "all verified",
             pick_ ? "chooser on" : "the MTP drafts (P3302 off)",
             double(dfl_->weight_bytes()) / 1073741824.0, double(dfl_->work_bytes()) / 1073741824.0,
             double(dfl::kRing) * dfl::kPosBytes * dfl::kLayers / 1048576.0,
             double(c_.max_rows) * kDflAux * kHidden * 2 / 1073741824.0, double(pb) / 1073741824.0);
}

int Engine::max_drafts() const {
  if (both_) return std::max(c_.ndraft, dfl_->ndraft());
  return active_ == kDraftDflash && dfl_ ? dfl_->ndraft() : c_.ndraft;
}

DflOpt Engine::dfl_opt() const {
  DflOpt o;
  if (patch::on(patch::spec_adapt) && patch::on(patch::dflash_rule)) {
    o.rule = &dfl_rule_;
    o.greedy = patch::on(patch::spec_greedy);
  }
  return o;
}

void Engine::dfl_force(int f) {
  if (!both_) qlog::fail("dflash", "dfl_force: one drafter is loaded (patch dflash2 off, or its files missing)");
  if (f < -1 || f > 1) qlog::fail("dflash", "dfl_force %d (−1 the chooser, 0 the MTP, 1 DFlash2)", f);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (pend_n_) pend_flush();
  dforce_ = f;
}

void Engine::pick_begin(int slot, bool greedy) {
  if (!both_ || slot < 0 || slot >= c_.slots) return;
  if (pick_) pick_->reset(slot);
  dby_[size_t(slot)] = -1;
  pick_ok_[size_t(slot)] = greedy || patch::on(patch::draft_pick_sampled);
}

void Engine::pend_flush() {
  if (!pend_n_) return;
  dfl_->feed(paux_, {DflRows{pend_slot_, pend_pos0_, pend_n_, 0}});
  pend_n_ = 0;
}

void Engine::pend_drop(int slot) {
  if (pend_slot_ == slot) pend_n_ = 0;
}

// an MTP round's kept rows r (aux rows r.row … of the last verify, still in aux_) for the block drafter's context: kept
// aside while the chooser may give it the slot (a round of one sequence), else a gap
void Engine::dfl_keep(const MtpRows& r, int B) {
  const size_t sl = size_t(r.slot);
  if (r.n <= 0 || r.pos0 + r.n <= dfl_end_[sl]) return;  // (nothing new)
  const bool keep = dforce_ < 0 && pick_ && pick_ok_[sl] && spec && B <= spec->rule.solo && r.pos0 == dfl_end_[sl] &&
                    r.n <= kDflPend;
  if (!keep) {
    pend_drop(r.slot);
    dfl_gap_[sl] = dfl_end_[sl] = r.pos0 + r.n;
    return;
  }
  if (pend_n_ && (pend_slot_ != r.slot || pend_pos0_ + pend_n_ != r.pos0 || pend_n_ + r.n > kDflPend)) pend_flush();
  const size_t rowb = size_t(kDflAux) * kHidden * sizeof(bf16);
  CUDA_CHECK(cudaMemcpyAsync(paux_ + size_t(pend_n_) * kDflAux * kHidden, aux_ + size_t(r.row) * kDflAux * kHidden,
                             size_t(r.n) * rowb, cudaMemcpyDeviceToDevice, s_));
  if (!pend_n_) pend_slot_ = r.slot, pend_pos0_ = r.pos0;
  pend_n_ += r.n;
  dfl_end_[sl] = r.pos0 + r.n;
}

// step(): the last verify's kept rows that no draft() took (a copy round that goes on, a round without drafting) —
// before this step overwrites their aux rows
void Engine::both_kept() {
  const int B = int(mrows_.size());
  if (dforce_ == 1) {  // every sequence on DFlash2: written now; the MTP's part of step() is skipped, so the rows end here
    std::vector<DflRows> rws;
    for (MtpRows& m : mrows_) {
      if (m.n > 0 && m.pos0 + m.n > dfl_end_[size_t(m.slot)]) {
        rws.push_back(DflRows{m.slot, m.pos0, m.n, m.row});
        dfl_end_[size_t(m.slot)] = m.pos0 + m.n;
      }
      m.pos0 += m.n, m.n = 0, m.next.clear();
    }
    mrows_open_ = false;
    if (!rws.empty()) dfl_->feed(aux_, rws);
    return;
  }
  for (const MtpRows& m : mrows_) dfl_keep(m, B);
}

// SpecTarget::commit: each sequence's round for the counters and the chooser (n rows verified, keep kept = the tokens
// it emitted)
void Engine::commit_both(const std::vector<SpecSeq*>& q, const std::vector<int>& n, const std::vector<int>& keep) {
  const int B = int(q.size());
  for (int b = 0; b < B; b++) {
    const int sl = q[size_t(b)]->slot, v = dby_[size_t(sl)];
    dby_[size_t(sl)] = -1;
    const int rows = n[size_t(b)], drafts = rows - 1, kp = keep[size_t(b)];
    if (v < 0 || vcopy_ || drafts < 1) continue;  // (no drafts of a drafter verified: not a round of one)
    const int d = v & 1;
    dcnt_[d] += 1, dcnt_[2 + d] += rows, dcnt_[4 + d] += kp;
    if (!pick_ || (v & 2) || B > 1 || !pick_ok_[size_t(sl)]) continue;  // (forced, shared, or a reply left to the MTP)
    const double verify = kV1[std::clamp(rows, 1, 16) - 1];
    const double draft = d ? kDflBlockMs + kDflFeedMs : kMtpA + kMtpB * drafts;
    const int full = d ? dfl_->ndraft() : mtp_nd_;
    pick_->round(sl, d, kp, verify + draft, kp == rows && drafts >= full);
  }
}

// SpecTarget::draft / draft_held with both drafters: the round's sequences by drafter (mrows_: the kept rows of the
// last verify by slot; n = 0: none — the first drafts after a prompt, or rows a step already took)
void Engine::draft_both(const std::vector<SpecSeq*>& q) {
  const int B = int(q.size());
  const bool solo = B <= spec->rule.solo;
  if (spec->ndraft() < max_drafts())
    qlog::fail("dflash", "the round loop holds %d drafts a round, the drafters up to %d", spec->ndraft(), max_drafts());
  std::vector<SpecSeq*> qm, qd;
  std::vector<MtpRows> rm, feed;
  std::vector<DflRows> rd;
  for (SpecSeq* s : q) {
    const size_t sl = size_t(s->slot);
    MtpRows r;
    r.slot = s->slot, r.pos0 = s->pos, r.n = 0;
    for (const MtpRows& m : mrows_)
      if (m.slot == s->slot) r = m;
    // the block drafter: forced, or the chooser's in a round of one sequence whose window is whole
    const bool ready = dfl_gap_[sl] == 0 || s->pos - dfl_gap_[sl] >= dfl::kWin - 1;
    const bool d = dforce_ >= 0 ? dforce_ == 1 : pick_ && pick_ok_[sl] && solo && ready && pick_->next(s->slot) == 1;
    dby_[sl] = (d ? 1 : 0) | (dforce_ >= 0 ? 2 : 0);
    if (!d) {
      if (r.n == 0) hold_pos_[sl] = -1;  // (the MTP's held row is its source)
      dfl_keep(r, B);
      qm.push_back(s), rm.push_back(std::move(r));
      continue;
    }
    qd.push_back(s);
    if (pend_n_) pend_flush();  // (older rows first: every row is written at its own position)
    if (r.n > 0 && r.pos0 + r.n > dfl_end_[sl]) {
      rd.push_back(DflRows{r.slot, r.pos0, r.n, r.row});
      dfl_end_[sl] = r.pos0 + r.n;
    } else {
      rd.push_back(DflRows{s->slot, s->pos, 0, 0});
    }
    if (r.n > 0 && dforce_ < 0) {  // the MTP's caches of the kept rows: the last row's next token is `last`
      r.next.push_back(s->last);
      feed.push_back(std::move(r));
    }
  }
  if (!feed.empty()) mtp_->feed(HN_, kHidden, feed, false);
  if (!qm.empty()) mtp_->draft(qm, HN_, kHidden, rm, *spec);
  if (!qd.empty()) {
    dfl_->draft(qd, aux_, rd, *spec, dfl_opt());
  }
  // the round's verify rows fit the step's logit rows: else the longest sequences give up their last drafts — a
  // length chosen from the counts alone, never from the drafts (exact)
  int rows = 0;
  for (const SpecSeq* s : q) rows += 1 + int(s->drafts.size());
  while (rows > c_.logit_rows) {
    SpecSeq* m = nullptr;
    for (SpecSeq* s : q)
      if (!m || s->drafts.size() > m->drafts.size()) m = s;
    if (!m || m->drafts.empty()) break;
    m->drafts.pop_back();
    if (m->qp.size() > m->drafts.size()) m->qp.pop_back();
    rows--;
  }
  mrows_open_ = false;
}

std::vector<std::pair<const char*, double>> Engine::pick_stats(bool reset) {
  long pr = 0, tk = 0;
  if (pick_)
    for (const SpecPick::Slot& s : pick_->s) pr += s.probes, tk += s.takeovers;
  const std::vector<std::pair<const char*, double>> out = {
      {"pick_rounds_mtp", dcnt_[0]},  {"pick_rounds_dflash", dcnt_[1]},     {"pick_rows_mtp", dcnt_[2]},
      {"pick_rows_dflash", dcnt_[3]}, {"pick_tokens_mtp", dcnt_[4]},        {"pick_tokens_dflash", dcnt_[5]},
      {"pick_probes", double(pr - pk_base_[0])}, {"pick_takeovers", double(tk - pk_base_[1])}};
  if (reset) {
    for (double& x : dcnt_) x = 0;
    pk_base_[0] = pr, pk_base_[1] = tk;
  }
  return out;
}

}  // namespace glm53f
