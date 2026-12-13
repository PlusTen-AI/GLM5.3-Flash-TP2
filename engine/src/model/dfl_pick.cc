// dfl_pick.cc — the engine's side of two drafters (patches 3301 dflash2, 3302 draft_pick, 3309 pick_every, 3310
// pick_shared; 3303 dflash_rule through dfl_opt): the DFlash2 block drafter (model/dflash.h) loaded beside the MTP layer
// (model/mtp.h), one drafter a round (P3310: one for the whole round), the chooser's accounting. model.cc holds the call sites only; nothing
// here runs while both_ is false (patch 3301 off, or the drafter's files missing).
//   who drafts   P3309 off (the base): a round of one sequence (≤ spec.rule.solo) of a greedy reply (temperature 0):
//                core/spec SpecPick's choice for the slot (P3302; off: the MTP) — the default is the MTP, the block
//                drafter is probed and takes over where it emits more tokens per table ms. Rounds of more sequences,
//                and sampled replies: always the MTP. P3309 on: every reply, greedy or sampled, is the chooser's (PickN
//                below), in rounds of one sequence and — P3310 — in rounds of several, one drafter for the whole
//                round (all MTP or all DFlash2, never mixed). dfl_force / dfl_force_slot / pick_script (tests): drafters (and counts) given.
//   lengths      each drafter's own stopping rule (P684 / P809 the MTP, P3303 DFlash2: draft j + 1 verified only while
//                the drafts' own q probabilities Π_{i≤j} q_i reach th[j + 1] — a stopping time of the drafts: exact for
//                drawn drafts and greedy ones alike). A round of one sequence: as before (the MTP's chain in pieces,
//                cut where the rule stops). P3310, a round of several: the same rule with the same thresholds on drafts
//                made whole — the MTP's sequences in one chain program to ke (no piece synchronizations; ke = 1 + the
//                longest its sequences' rules kept last time, 2 … 5: a count from their history), the block drafter's
//                in one batched forward — then each sequence's drafts cut by its rule. (Tried first, 12-13: counts chosen
//                before drafting from each sequence's measured acceptance by depth against the round's marginal verify
//                row — lane c 4 109.9 → 108.0 tok/s: without the drafts' own confidences the counts stay short.)
//   kept current the drafter that does not draft a round still gets the round's kept rows, so the other can take the
//                sequence at any round:
//                · the MTP's caches: fed with a DFlash2 round's kept rows (their hidden rows + next tokens; the last
//                  row's next token is the sequence's `last`) before the block is drafted;
//                · the block drafter's context: an MTP round's kept aux rows are copied aside (paux_, ≤ kDflPend rows
//                  a slot at consecutive positions — a device copy of 40 KiB a row instead of the two context GEMMs)
//                  and written when the block drafter next drafts that slot, when its rows are full, before a prefix
//                  checkpoint is saved or a plain step writes the slot. P3309 off: only in rounds of one sequence the
//                  chooser may give the block drafter (c = 4 as before: the slot's context then has a gap, dfl_gap_,
//                  and the block drafter is not chosen for it until its whole window, dfl::kWin − 1 positions, was
//                  written again); P3309 on: in every round.
//   chooser      SpecTarget::commit → the chooser's round with the sequence's share of the round's table ms
//                (constants below: no clock, so both ranks and every replay choose alike); copy rounds and forced
//                rounds are not its rounds.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/step.h"  // parse_list
#include "kernels/dflash/dflash.h"
#include "model/model.h"
#include "model/patches.h"

namespace glm53f {

namespace {
// Table ms of a one-sequence round — the base chooser's costs (constants: no clock). Verify by rows: 1 and 2 rows
// measured 12-02 (35.6 / 44.0 ms), then 6.0 ms a row — the 12-12 rounds' means at 3.3 / 4.8 / 5.3 / 7.2 / 8.0 rows a
// round: 52.2 / 59.7 / 65.7 / 76.1 / 80.1 ms (2026-12-12). The
// MTP's chain: 0.15 + 1.65 ms a draft (run1.txt). A DFlash2 block with P3300: 3.8 ms (runA.txt: 3.71 … 3.91), + the
// MTP's caches of the kept rows (est. 0.6)
constexpr double kV1[16] = {35.6, 44.0, 50.0, 56.0, 62.0, 68.0, 74.0, 80.0,
                            86.0, 92.0, 98.0, 104.0, 110.0, 116.0, 122.0, 128.0};
constexpr double kMtpA = 0.15, kMtpB = 1.65;
constexpr double kDflBlockMs = 3.8, kDflFeedMs = 0.6;
// P3309: verify ms of a step of B sequences and R rows in all = f(R) + kSeqMs · (B − 1) — f through the measured
// verify widths (2026-12-12 decode profile, prose at 8K: B 1 × 1 … 8 rows 34.6 41.7 48.8 54.3 58.5 62.4 68.0 73.5 ms;
// B 4 × 1 … 8 rows, R 4 … 32: 60.9 82.4 100.3 117.6 129.3 141.8 153.3 164.9 — less 3 · kSeqMs above 8 rows), 2.5 ms a
// row past 32 (12-12 rounds of 8 sequences: 21.0 → 38.7 rows a round, 132.7 → 176.1 ms)
constexpr double kSeqMs = 2.5;
constexpr int kFN = 10;
constexpr double kFR[kFN] = {1, 2, 3, 4, 8, 12, 16, 20, 24, 32};
constexpr double kFT[kFN] = {34.6, 41.7, 48.8, 54.3, 73.5, 92.8, 110.1, 121.8, 134.3, 157.4};
double fms(double R) {
  if (R <= kFR[0]) return kFT[0];
  for (int i = 1; i < kFN; i++)
    if (R <= kFR[i]) return kFT[i - 1] + (kFT[i] - kFT[i - 1]) * (R - kFR[i - 1]) / (kFR[i] - kFR[i - 1]);
  return kFT[kFN - 1] + 2.5 * (R - kFR[kFN - 1]);
}
double tms(int B, double R) { return fms(R) + kSeqMs * (B - 1); }
// P3309's drafting ms of a round: the MTP's chain of ke drafts for Bm sequences 0.15 + ke (1.65 + 0.22 (Bm − 1)) (12-13
// harness: B 1 ~3 drafts 5.2 ms; B 4, 2 drafts 4.65 … 5.19 ms, ~5 drafts ~11.6 ms), the block drafter for Bd sequences
// with the MTP's caches of their kept rows 3.8 + 0.15 (Bd − 1) (B 1: 3.6 … 3.9 ms; 12-12 B 4 forward 3.81)
double mtp_ms(int Bm, double ke) { return Bm > 0 ? kMtpA + ke * (kMtpB + 0.22 * (Bm - 1)) : 0.0; }
double dfl_ms(int Bd) { return Bd > 0 ? 3.8 + 0.15 * (Bd - 1) : 0.0; }
// P3303's thresholds th[2 …] for the block drafter (core/spec.h's formula: th_j = θ / r_j, θ = λ · ΔT / 1000): λ =
// 52.3 tok/s (the default's three RigMark contents pooled, 12-12 run1.txt), ΔT = 6.2 ms (one more verify row: the
// block is one forward whatever is kept) → θ = 0.324; r_j = a_j / a_{j−1} of the block drafter's own greedy rates with
// all 7 verified (12-12, dfl/raw/runA.txt arm dfl7, the three contents' 2,822 rounds: a_1 … a_7 = .753 .547 .420 .338
// .285 .238 .202 → r_2 … r_7 = .727 .767 .806 .841 .837 .850). The rule arms of that run ran with these values.
// G53_DFL_TH / G53_DFL_THG = "t2,t3,…" override (sampled / greedy sequences; both ranks read the env)
constexpr float kDflTh[kSpecRuleMax + 1] = {0.f,  0.f,  .45f, .42f, .40f, .39f, .39f, .38f, .38f,
                                            .38f, .38f, .38f, .38f, .38f, .38f, .38f, .38f};
}  // namespace

// ---- P3309: the drafter of each sequence (every temperature, every round size) ------------------------------------
// Each sequence's windows (by drafter: its rounds, emitted tokens and verify rows, decayed 7/8 a round of that drafter)
// say what a round of that drafter gives it. Start on the MTP; a sequence drafts `probe` rounds with the block drafter
// after `up` MTP rounds in a row that verified its whole chain with every draft accepted (at most one every per / 4
// rounds), and on the block drafter `probe` rounds with the MTP every `per` rounds (its window then up to date). The
// round decision (Engine::pick_round) gives the round's other sequences the assignment with the most expected tokens
// per table ms of the whole round — the verify of all their rows, the block forward once if any sequence takes it, the
// MTP chain once to its sequences' longest — among: as now, all on the MTP, all on the block drafter (and in a round
// of one, its own better one); another than now only when it is ahead by `margin`. A probe after which its drafter is
// not taken doubles `per` (≤ period_max; back to `period` when taken).
void PickN::reset(int slot) {
  Slot& q = s.at(size_t(slot));
  const Slot o = q;
  q = Slot{};
  q.per = period;
  q.rounds[0] = o.rounds[0], q.rounds[1] = o.rounds[1], q.probes = o.probes, q.takeovers = o.takeovers;
}

void PickN::round(int slot, int d, int emitted, int rows, bool full) {
  Slot& q = s.at(size_t(slot));
  if (d < 0 || d > 1 || rows < 1) return;
  q.rounds[d]++;
  q.wn[d] = q.wn[d] * 0.875 + 1.0, q.wt[d] = q.wt[d] * 0.875 + emitted, q.wr[d] = q.wr[d] * 0.875 + rows;
  if (q.probing >= 0) {
    if (d == q.probing && --q.left <= 0) q.probing = -1, q.judge = true, q.since = 0, q.full_run = 0;
    return;
  }
  q.since++, q.last_early++;
  q.full_run = d == 0 && full ? q.full_run + 1 : 0;
  // on the MTP: probed only after `up` saturated rounds (its whole chain verified, every draft accepted — the only
  // rounds a longer block can add tokens to); a reply that never saturates keeps the MTP's rounds, so a sampled one is
  // the reply the base gives (the same drafts, the same draws). On the block drafter: the MTP probed every `per`.
  const bool early = q.cur == 0 && q.full_run >= up && q.last_early >= q.per / 4 && q.since >= probe;
  if ((q.cur == 1 && q.since >= q.per) || early) {
    q.probing = 1 - q.cur, q.left = probe, q.probes++;
    if (early) q.last_early = 0;
  }
}

// the round decision (above): dv[b] < 0 → this round's drafter; a sequence on a probe drafts with its probe drafter
void Engine::pick_round(const std::vector<SpecSeq*>& q, std::vector<int>& dv, const std::vector<char>& ready) {
  const int B = int(q.size());
  // a round of several probes together: when one sequence's probe is due, every other one of the round probes too
  // (a lone probe would make the round pay the block forward and the MTP chain both)
  bool due = false;
  for (int b = 0; b < B; b++) due |= dv[size_t(b)] < 0 && pickn_->s[size_t(q[size_t(b)]->slot)].probing >= 0;
  if (due && B > 1)
    for (int b = 0; b < B; b++) {
      PickN::Slot& z = pickn_->s[size_t(q[size_t(b)]->slot)];
      if (dv[size_t(b)] < 0 && z.probing < 0) z.probing = 1 - z.cur, z.left = pickn_->probe, z.probes++;
    }
  std::vector<int> fix(size_t(B), -1);  // the given and the probing: their drafter in every option
  for (int b = 0; b < B; b++) {
    const PickN::Slot& z = pickn_->s[size_t(q[size_t(b)]->slot)];
    if (dv[size_t(b)] >= 0) fix[size_t(b)] = dv[size_t(b)];
    else if (z.probing >= 0) fix[size_t(b)] = z.probing == 1 && !ready[size_t(b)] ? 0 : z.probing;
  }
  auto seen = [&](int b, int d) { return pickn_->s[size_t(q[size_t(b)]->slot)].wn[d] > 0.0; };
  auto tok = [&](int b, int d) {
    const PickN::Slot& z = pickn_->s[size_t(q[size_t(b)]->slot)];
    return z.wn[d] > 0 ? z.wt[d] / z.wn[d] : 1.0;
  };
  auto rws = [&](int b, int d) {
    const PickN::Slot& z = pickn_->s[size_t(q[size_t(b)]->slot)];
    return z.wn[d] > 0 ? z.wr[d] / z.wn[d] : 1.0;
  };
  // expected tokens per table ms of the round under an assignment (MTP chain: its sequences' longest kept, ⌈mean⌉ —
  // in a round of one the mean: the chain stops with the rule)
  auto eff = [&](const std::vector<int>& a) {
    double t = 0, r = 0, mk = 0;
    int bd = 0, bm = 0;
    for (int b = 0; b < B; b++) {
      t += tok(b, a[size_t(b)]), r += rws(b, a[size_t(b)]);
      if (a[size_t(b)]) bd++;
      else bm++, mk = std::max(mk, mavg_[size_t(q[size_t(b)]->slot)]);
    }
    const double ke = B > 1 ? std::clamp(std::ceil(mk - 0.25), 2.0, double(mtp_nd_)) : std::max(1.0, mk);
    return t / (tms(B, r) + dfl_ms(bd) + mtp_ms(bm, ke));
  };
  const size_t nb = static_cast<size_t>(B);
  std::vector<int> now(nb, 0), m0(nb, 0), m1(nb, 0), own(nb, 0);
  bool ok1 = true;
  for (int b = 0; b < B; b++) {
    const int sl = q[size_t(b)]->slot;
    const int c = pickn_->s[size_t(sl)].cur == 1 && ready[size_t(b)] && seen(b, 1) ? 1 : 0;
    if (fix[size_t(b)] >= 0) {
      now[size_t(b)] = m0[size_t(b)] = m1[size_t(b)] = own[size_t(b)] = fix[size_t(b)];
      continue;
    }
    now[size_t(b)] = c, m0[size_t(b)] = 0, m1[size_t(b)] = 1;
    ok1 = ok1 && ready[size_t(b)] && seen(b, 1);
    // its own better one: a round of B sequences like it with either drafter
    own[size_t(b)] = 0;
    if (ready[size_t(b)] && seen(b, 1)) {
      const double e0 = tok(b, 0) / (tms(B, B * rws(b, 0)) + mtp_ms(B, std::max(1.0, mavg_[size_t(sl)])));
      const double e1 = tok(b, 1) / (tms(B, B * rws(b, 1)) + dfl_ms(B));
      own[size_t(b)] = e1 > e0 ? 1 : 0;
    }
  }
  // a sequence moves onto the block drafter only right after its probe (a window just measured), never on an old one
  bool judged = false;
  for (int b = 0; b < B; b++) judged |= fix[size_t(b)] < 0 && pickn_->s[size_t(q[size_t(b)]->slot)].judge;
  auto ups = [&](const std::vector<int>& o) {
    for (int b = 0; b < B; b++)
      if (fix[size_t(b)] < 0 && o[size_t(b)] == 1 && pickn_->s[size_t(q[size_t(b)]->slot)].cur == 0) return true;
    return false;
  };
  std::vector<int> best = now;
  double eb = eff(now) * (1.0 + pickn_->margin);
  for (const std::vector<int>* o : {&m0, &m1, &own}) {
    if ((o == &m1 && !ok1) || (o == &own && B > 1)) continue;  // (a round of several: one drafter for all, no mix)
    if (!judged && ups(*o)) continue;
    const double e = eff(*o);
    if (e > eb) best = *o, eb = e;
  }
  for (int b = 0; b < B; b++) {
    PickN::Slot& z = pickn_->s[size_t(q[size_t(b)]->slot)];
    if (fix[size_t(b)] < 0) {
      const bool take = best[size_t(b)] != z.cur;
      if (take) z.cur = best[size_t(b)], z.since = 0, z.full_run = 0, z.per = pickn_->period, z.takeovers++;
      else if (z.judge) z.per = std::min(z.per * 2, pickn_->period_max);  // (a probe whose drafter was not taken)
      z.judge = false;
    }
    if (dv[size_t(b)] < 0) dv[size_t(b)] = best[size_t(b)];
  }
}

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
  pend_pos0_.assign(size_t(S), 0), pend_n_.assign(size_t(S), 0);
  dfs_.assign(size_t(S), -1), mavg_.assign(size_t(S), 2.0);
  pscript_.assign(size_t(S), {}), ptrace_.assign(size_t(S), {}), pscript_at_.assign(size_t(S), 0);
  const size_t pb = size_t(S) * kDflPend * kDflAux * kHidden * sizeof(bf16);
  CUDA_CHECK(cudaMalloc(&paux_, pb));
  CUDA_CHECK(cudaMemset(paux_, 0, pb));
  if (patch::on(patch::draft_pick)) {
    pick_ = std::make_unique<SpecPick>();
    pick_->init(S);
  }
  pickn_ = std::make_unique<PickN>();  // (P3309: switched at run time; host state only)
  pickn_->init(S);
  qlog::info("dflash", "rank %d · two drafters (patch dflash2): the MTP %d drafts · DFlash2 %d (%s) · %s · weights %.2f "
             "GiB · work %.2f GiB · rings %.1f MiB a slot · aux rows %.2f GiB · rows kept aside %.3f GiB", c_.rank,
             mtp_nd_, dfl_->ndraft(),
             patch::on(patch::dflash_rule) ? "the stopping rule" : "all verified",
             !pick_ ? "the MTP drafts (P3302 off)"
             : patch::on(patch::pick_every) ? (patch::on(patch::pick_shared) ? "chooser on, every round" : "chooser on, every temperature")
             : "chooser on",
             double(dfl_->weight_bytes()) / 1073741824.0, double(dfl_->work_bytes()) / 1073741824.0,
             double(dfl::kRing) * dfl::kPosBytes * dfl::kLayers / 1048576.0,
             double(c_.max_rows) * kDflAux * kHidden * 2 / 1073741824.0, double(pb) / 1073741824.0);
}

bool Engine::every_on() const { return pick_ && pickn_ && patch::on(patch::pick_every); }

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
  pend_flush();
  dforce_ = f;
}

void Engine::dfl_force_slot(int slot, int f) {
  if (!both_) qlog::fail("dflash", "dfl_force_slot: one drafter is loaded");
  if (f < -1 || f > 1 || slot < 0 || slot >= c_.slots) qlog::fail("dflash", "dfl_force_slot %d %d", slot, f);
  dfs_[size_t(slot)] = f;
}

void Engine::pick_script(int slot, const std::vector<int>& d, const std::vector<int>& n) {
  if (!both_) qlog::fail("dflash", "pick_script: one drafter is loaded");
  if (slot < 0 || slot >= c_.slots || d.size() != n.size()) qlog::fail("dflash", "pick_script: slot %d", slot);
  auto& v = pscript_[size_t(slot)];
  v.clear();
  for (size_t i = 0; i < d.size(); i++) v.emplace_back(d[i] ? 1 : 0, n[i]);
  pscript_at_[size_t(slot)] = 0;
}

std::vector<std::pair<int, int>> Engine::pick_trace(int slot) const {
  if (!both_ || slot < 0 || slot >= c_.slots) return {};
  return ptrace_[size_t(slot)];
}

void Engine::pick_begin(int slot, bool greedy) {
  if (!both_ || slot < 0 || slot >= c_.slots) return;
  if (pick_) pick_->reset(slot);
  if (pickn_) pickn_->reset(slot);
  dby_[size_t(slot)] = -1;
  pick_ok_[size_t(slot)] = greedy;  // (the base chooser's replies; P3309: every reply — P3305 merged into it)
  mavg_[size_t(slot)] = 2.0;
  ptrace_[size_t(slot)].clear();
}

// a copy in a shared round: the drafts in hand are no drafter's now (commit_both skips a slot without one)
void Engine::copy_round(int slot) {
  if (both_ && slot >= 0 && slot < c_.slots) dby_[size_t(slot)] = -1;
}

// ---- the block drafter's context rows kept aside, per slot ---------------------------------------------------------
void Engine::pend_add(int slot, int pos0, int n, int row) {
  const size_t sl = size_t(slot);
  if (n <= 0) return;
  if (pos0 > dfl_end_[sl]) dfl_gap_[sl] = pos0;  // (rows it never got: the window is whole again kWin − 1 on)
  if (pend_n_[sl] && (pend_pos0_[sl] + pend_n_[sl] != pos0 || pend_n_[sl] + n > kDflPend)) pend_flush(slot);
  if (n > kDflPend) {  // (more than a slot keeps aside: written now)
    dfl_->feed(aux_, {DflRows{slot, pos0, n, row}});
    dfl_end_[sl] = pos0 + n;
    return;
  }
  const size_t rowb = size_t(kDflAux) * kHidden * sizeof(bf16);
  bf16* dst = paux_ + (sl * kDflPend + size_t(pend_n_[sl])) * kDflAux * kHidden;
  CUDA_CHECK(cudaMemcpyAsync(dst, aux_ + size_t(row) * kDflAux * kHidden, size_t(n) * rowb, cudaMemcpyDeviceToDevice, s_));
  if (!pend_n_[sl]) pend_pos0_[sl] = pos0;
  pend_n_[sl] += n;
  dfl_end_[sl] = pos0 + n;
}

void Engine::pend_flush(int slot) {
  if (!both_ || slot < 0 || slot >= c_.slots) return;
  const size_t sl = size_t(slot);
  if (!pend_n_[sl]) return;
  dfl_->feed(paux_, {DflRows{slot, pend_pos0_[sl], pend_n_[sl], int(sl) * kDflPend}});
  pend_n_[sl] = 0;
}

void Engine::pend_flush() {
  if (!both_) return;
  for (int s = 0; s < c_.slots; s++) pend_flush(s);
}

void Engine::pend_drop(int slot) {
  if (both_ && slot >= 0 && slot < c_.slots) pend_n_[size_t(slot)] = 0;
}

// the base (P3309 off): an MTP round's kept rows r (aux rows r.row … of the last verify, still in aux_) for the block
// drafter's context — kept aside while the chooser may give it the slot (a round of one sequence), else a gap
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
  pend_add(r.slot, r.pos0, r.n, r.row);
}

// step(): the last verify's kept rows that no draft() took (a copy round that goes on, a round without drafting) —
// before this step overwrites their aux rows
void Engine::both_kept() {
  const int B = int(mrows_.size());
  if (dforce_ == 1) {  // every sequence on DFlash2: written now; the MTP's part of step() is skipped, so the rows end here
    std::vector<DflRows> rws;
    for (MtpRows& m : mrows_) {
      if (m.n > 0 && m.pos0 + m.n > dfl_end_[size_t(m.slot)]) {
        pend_flush(m.slot);
        rws.push_back(DflRows{m.slot, m.pos0, m.n, m.row});
        dfl_end_[size_t(m.slot)] = m.pos0 + m.n;
      }
      m.pos0 += m.n, m.n = 0, m.next.clear();
    }
    mrows_open_ = false;
    if (!rws.empty()) dfl_->feed(aux_, rws);
    return;
  }
  // (P3309: rounds the chooser acts on — one sequence, or several with P3310; others as the base)
  const bool nr = every_on() && spec && (B <= spec->rule.solo || patch::on(patch::pick_shared));
  for (const MtpRows& m : mrows_) {
    if (!nr) dfl_keep(m, B);
    else if (m.n > 0 && m.pos0 + m.n > dfl_end_[size_t(m.slot)]) pend_add(m.slot, m.pos0, m.n, m.row);
  }
}

// SpecTarget::commit: each sequence's round for the counters and the chooser (n rows verified, keep kept = the tokens
// it emitted)
void Engine::commit_both(const std::vector<SpecSeq*>& q, const std::vector<int>& n, const std::vector<int>& keep) {
  const int B = int(q.size());
  const bool every = every_on(), shared = every && patch::on(patch::pick_shared);
  const bool nr = every && (B <= 1 || shared);  // (P3309's rounds: one sequence, or several with P3310)
  for (int b = 0; b < B; b++) {
    const int sl = q[size_t(b)]->slot, v = dby_[size_t(sl)];
    dby_[size_t(sl)] = -1;
    const int rows = n[size_t(b)], drafts = rows - 1, kp = keep[size_t(b)];
    if (v < 0 || vcopy_ || drafts < 1) continue;  // (no drafts of a drafter verified: not a round of one)
    const int d = v & 1;
    dcnt_[d] += 1, dcnt_[2 + d] += rows, dcnt_[4 + d] += kp;
    if (B > 1) dcnt_[6 + d] += 1, dcnt_[8 + d] += kp;
    const int full = d ? dfl_->ndraft() : mtp_nd_;
    if (every) {
      if (nr && !(v & 2)) pickn_->round(sl, d, kp, rows, kp == rows && drafts >= full);  // (forced: not the chooser's)
      continue;
    }
    if (!pick_ || (v & 2) || B > 1 || !pick_ok_[size_t(sl)]) continue;  // (forced, shared, or a reply left to the MTP)
    const double verify = kV1[std::clamp(rows, 1, 16) - 1];
    const double draft = d ? kDflBlockMs + kDflFeedMs : kMtpA + kMtpB * drafts;
    pick_->round(sl, d, kp, verify + draft, kp == rows && drafts >= full);
  }
}

// SpecTarget::draft / draft_held with both drafters: the round's sequences by drafter (mrows_: the kept rows of the
// last verify by slot; n = 0: none — the first drafts after a prompt, or rows a step already took)
void Engine::draft_both(const std::vector<SpecSeq*>& q) {
  const int B = int(q.size());
  const bool solo = B <= spec->rule.solo;
  const bool every = every_on();
  const bool shared = every && !solo && patch::on(patch::pick_shared);
  const bool nr = every && (solo || shared);  // (P3309's rounds; a round of several without P3310: the base's)
  if (spec->ndraft() < max_drafts())
    qlog::fail("dflash", "the round loop holds %d drafts a round, the drafters up to %d", spec->ndraft(), max_drafts());
  std::vector<int> dv(static_cast<size_t>(B), 0), len(static_cast<size_t>(B), -1);
  std::vector<char> rdy(static_cast<size_t>(B)), given(static_cast<size_t>(B), 1);
  for (int b = 0; b < B; b++) {  // who drafts each sequence (and a test's count)
    const SpecSeq* s = q[size_t(b)];
    const size_t sl = size_t(s->slot);
    // the block drafter: given, or the chooser's where its window is whole
    const bool ready = dfl_gap_[sl] == 0 || s->pos - dfl_gap_[sl] >= dfl::kWin - 1;
    rdy[size_t(b)] = ready;
    int d = 0;
    if (pscript_at_[sl] < pscript_[sl].size()) {
      const auto& x = pscript_[sl][pscript_at_[sl]++];
      d = x.first, len[size_t(b)] = x.second;
    } else if (dforce_ >= 0) {
      d = dforce_;
    } else if (dfs_[sl] >= 0) {
      d = dfs_[sl];
    } else {
      given[size_t(b)] = 0;
      if (every) d = solo || shared ? -1 : 0;  // (P3309: the round decision below)
      else d = pick_ && pick_ok_[sl] && solo && ready && pick_->next(s->slot) == 1;
    }
    dv[size_t(b)] = d;
  }
  if (nr) pick_round(q, dv, rdy);
  for (int b = 0; b < B; b++) dby_[size_t(q[size_t(b)]->slot)] = (dv[size_t(b)] ? 1 : 0) | (given[size_t(b)] ? 2 : 0);
  std::vector<SpecSeq*> qm, qd;
  std::vector<MtpRows> rm, feed;
  std::vector<DflRows> rd;
  std::vector<int> lm, ld;
  for (int b = 0; b < B; b++) {
    SpecSeq* s = q[size_t(b)];
    const size_t sl = size_t(s->slot);
    MtpRows r;
    r.slot = s->slot, r.pos0 = s->pos, r.n = 0;
    for (const MtpRows& m : mrows_)
      if (m.slot == s->slot) r = m;
    const bool fresh = r.n > 0 && r.pos0 + r.n > dfl_end_[sl];
    if (!dv[size_t(b)]) {
      if (r.n == 0) hold_pos_[sl] = -1;  // (the MTP's held row is its source)
      if (!nr) dfl_keep(r, B);
      else if (fresh) pend_add(s->slot, r.pos0, r.n, r.row);
      qm.push_back(s), rm.push_back(std::move(r)), lm.push_back(len[size_t(b)]);
      continue;
    }
    qd.push_back(s), ld.push_back(len[size_t(b)]);
    if (nr) {  // every row from paux_: the slot's rows kept aside, this round's appended
      if (fresh) pend_add(s->slot, r.pos0, r.n, r.row);
      if (pend_n_[sl] && pend_pos0_[sl] + pend_n_[sl] != s->pos) pend_flush(s->slot);
      rd.push_back(pend_n_[sl] ? DflRows{s->slot, pend_pos0_[sl], pend_n_[sl], int(sl) * kDflPend}
                               : DflRows{s->slot, s->pos, 0, 0});
      pend_n_[sl] = 0;  // (written by the draft's context pass)
    } else {
      pend_flush();  // (older rows first: every row is written at its own position)
      if (fresh) {
        rd.push_back(DflRows{r.slot, r.pos0, r.n, r.row});
        dfl_end_[sl] = r.pos0 + r.n;
      } else {
        rd.push_back(DflRows{s->slot, s->pos, 0, 0});
      }
    }
    if (r.n > 0 && dforce_ < 0) {  // the MTP's caches of the kept rows: the last row's next token is `last`
      r.next.push_back(s->last);
      feed.push_back(std::move(r));
    }
  }
  if (!feed.empty()) mtp_->feed(HN_, kHidden, feed, false);
  const bool adapt = patch::on(patch::spec_adapt), grule = adapt && patch::on(patch::spec_greedy);
  if (!qm.empty()) {
    // the chain's length: given counts (a test's script); P3310 in a round of several, the most drafts its sequences'
    // rules keep (each one's decayed mean, ⌈·⌉, 2 … the MTP's count — a count from their history: every chain step
    // costs all of them); else 0 — the MTP's own (pieces in a round of one)
    int ke = 0;
    for (size_t i = 0; i < qm.size(); i++) {
      if (lm[i] >= 0) ke = std::max(ke, lm[i]);
      else if (shared && adapt) ke = std::max(ke, std::clamp(int(std::ceil(mavg_[size_t(qm[i]->slot)] - 0.25)), 2, mtp_nd_));
    }
    mtp_->draft(qm, HN_, kHidden, rm, *spec, ke);  // (ke > 0: the whole chain to ke, one program)
    const SpecRule& mr = spec->rule;  // (the same thresholds at every round size)
    for (size_t i = 0; i < qm.size(); i++) {
      SpecSeq* s = qm[i];
      const size_t sl = size_t(s->slot);
      size_t k = s->drafts.size();
      const bool g = !(s->temp > 0.f), ruled = adapt && (!g || grule);
      bool on = false;  // (the rule would draft one more than the chain made)
      if (lm[i] >= 0) {
        k = size_t(lm[i]);
      } else if (ke > 0) {  // the rule on these drafts (P684; greedy ones with P809, else SpecRule::fixed)
        if (!ruled) {
          k = std::min(k, size_t(spec->rule.fixed));
        } else if (s->qp.size() >= k && k > 0) {
          int n = 1;
          while (n < int(k) && mr.next(s->qp.data(), n, int(k), g)) n++;
          on = n == int(k) && n < mtp_nd_ && mr.next(s->qp.data(), n, mtp_nd_, g);
          k = size_t(n);
        }
      }
      if (s->drafts.size() > k) s->drafts.resize(k);
      if (s->qp.size() > k) s->qp.resize(k);
      if (lm[i] < 0 && ruled && rm[i].n > 0) mavg_[sl] =mavg_[sl] * 0.75 + 0.25 * (int(s->drafts.size()) + (on ? 1 : 0));
    }
  }
  if (!qd.empty()) {
    DflOpt o = dfl_opt();
    SpecRule rs;  // P3310: the block drafter's rule (P3303) in a round of several too
    if (o.rule && shared) {
      rs = *o.rule;
      rs.solo = kSpecRuleMax;
      o.rule = &rs;
    }
    std::vector<int> lv;
    if (std::any_of(ld.begin(), ld.end(), [](int x) { return x >= 0; })) {
      for (int x : ld) lv.push_back(x >= 0 ? x : dfl_->ndraft());
      o.len = &lv;
    }
    dfl_->draft(qd, nr ? paux_ : aux_, rd, *spec, o);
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
  for (int b = 0; b < B; b++)  // (tests: the trace a replay scripts)
    ptrace_[size_t(q[size_t(b)]->slot)].emplace_back(dv[size_t(b)], int(q[size_t(b)]->drafts.size()));
  mrows_open_ = false;
}

std::vector<std::pair<const char*, double>> Engine::pick_stats(bool reset) {
  long pr = 0, tk = 0;
  const bool every = every_on();
  if (every) {
    for (const PickN::Slot& s : pickn_->s) pr += s.probes, tk += s.takeovers;
  } else if (pick_) {
    for (const SpecPick::Slot& s : pick_->s) pr += s.probes, tk += s.takeovers;
  }
  const std::vector<std::pair<const char*, double>> out = {
      {"pick_rounds_mtp", dcnt_[0]},  {"pick_rounds_dflash", dcnt_[1]},     {"pick_rows_mtp", dcnt_[2]},
      {"pick_rows_dflash", dcnt_[3]}, {"pick_tokens_mtp", dcnt_[4]},        {"pick_tokens_dflash", dcnt_[5]},
      {"pick_shared_mtp", dcnt_[6]},  {"pick_shared_dflash", dcnt_[7]},     {"pick_shared_tok_mtp", dcnt_[8]},
      {"pick_shared_tok_dflash", dcnt_[9]},
      {"pick_probes", double(pr - pk_base_[0])}, {"pick_takeovers", double(tk - pk_base_[1])}};
  if (reset) {
    for (double& x : dcnt_) x = 0;
    pk_base_[0] = pr, pk_base_[1] = tk;
  }
  return out;
}

}  // namespace glm53f
