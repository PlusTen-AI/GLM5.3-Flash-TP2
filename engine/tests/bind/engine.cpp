// engine.cpp — binding of the whole engine (engine/src), iface 1 (docs/iface.md): init(cfg), step (logits copied
// out), fill, verify / commit, reset, taps — and the server's calls: run (a step whose last row of each sequence is
// sampled on the GPU: penalties, temperature, min_p, top-k, top-p; kernels/sample), penalty state per slot, the
// speculative round loop (core/spec with the model's target; the drafter model/mtp when the build has it). Built by
// tests/ext.py (family "engine": every source under src/). Every rank makes the same calls (tools/tp2.sh runs both;
// the server mirrors rank 0's).
// Kinds → kernels (docs/iface.md §1.3), GLM: fill (PROMPT, INJECT) → the prefill kernels (several sequences too:
// server.prefill_pack — each row the bits of its sequence alone); step / run LAST and INJECT → per sequence, the prefill
// kernels for a sequence of more than 16 rows, else decode (a step of several whose sequences take both runs as one
// engine step per kind: step_k); step PROMPT (tests) → prefill; DECODE → decode; VERIFY → decode with the KDA verify
// records (commit() keeps a prefix). The kind also goes to the engine (Engine::next_kind): with P4004 moe_dec_a16 the
// decoder experts of every step but PROMPT / LAST run W4A16.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/spec.h"
#include "core/stage.h"
#include "kernels/sample/sample.h"
#include "model/model.h"
#include "model/patches.h"
#include "model/vision.h"
#include "iface_bind.h"
#include "lp_bind.h"

using namespace glm53f;

namespace {
std::unique_ptr<Engine> g_e;
std::unique_ptr<Vision> g_vis;   // the vision tower (model/vision.h): weights on rank 0 (own:0), inert on rank 1
std::unique_ptr<Spec> g_spec;
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;     // per slot
// slots whose spec_begin(draft false) left their first drafts to spec_draft (server.prefill_gather_ms: a packed LAST
// step's sequences — their drafts are made from their held prompt rows there, not from a verify's kept rows)
std::set<int> g_first;
std::vector<PenSeen> g_pen;      // per slot; cnt == nullptr until pen_begin
const float* g_last_verify = nullptr;
float* g_cat = nullptr;  // step_k: a split step's logit rows in the step's order (made at the first split: slots rows)
int g_dcap = 0;  // tests (drafter_use): the MTP's drafts kept a round below its init count (its chain runs that many)
void dcap(const std::vector<SpecSeq*>& q) {
  if (g_dcap > 0)
    for (SpecSeq* x : q)
      if (int(x->drafts.size()) > g_dcap) x->drafts.resize(g_dcap), x->qp.resize(std::min<size_t>(x->qp.size(), g_dcap));
}
int g_last_verify_rows = 0;

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
struct Samp {
  int cap = 0;
  float *temp = nullptr, *top_p = nullptr, *min_p = nullptr, *prob = nullptr;
  int *top_k = nullptr, *tok = nullptr, *start = nullptr, *ids = nullptr;
  uint64_t *seed = nullptr, *ctr = nullptr;
  PenSeq* seqs = nullptr;
  int ids_cap = 0;
} g_s;

void samp_init(int cap) {
  g_s.cap = cap;
  g_s.temp = dalloc<float>(cap), g_s.top_p = dalloc<float>(cap), g_s.min_p = dalloc<float>(cap);
  g_s.prob = dalloc<float>(cap), g_s.top_k = dalloc<int>(cap), g_s.tok = dalloc<int>(cap);
  g_s.start = dalloc<int>(cap + 1), g_s.seed = dalloc<uint64_t>(cap), g_s.ctr = dalloc<uint64_t>(cap);
  g_s.seqs = dalloc<PenSeq>(cap);
  std::vector<int> st(cap + 1);
  for (int i = 0; i <= cap; i++) st[i] = i;
  CUDA_CHECK(cudaMemcpy(g_s.start, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
}
void samp_free() {
  for (void* p : {(void*)g_s.temp, (void*)g_s.top_p, (void*)g_s.min_p, (void*)g_s.prob, (void*)g_s.top_k,
                  (void*)g_s.tok, (void*)g_s.start, (void*)g_s.ids, (void*)g_s.seed, (void*)g_s.ctr, (void*)g_s.seqs})
    if (p) cudaFree(p);
  for (auto& p : g_pen) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
  g_pen.clear();
  g_s = Samp{};
}
const int* dev_ids(const std::vector<int>& v, cudaStream_t s) {
  if (int(v.size()) > g_s.ids_cap) {
    if (g_s.ids) cudaFree(g_s.ids);
    g_s.ids_cap = std::max<int>(int(v.size()), 4096);
    g_s.ids = dalloc<int>(g_s.ids_cap);
  }
  CUDA_CHECK(cudaMemcpyAsync(g_s.ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice, s));
  return g_s.ids;
}
torch::Tensor rows_out(const float* lg, int R) {
  auto out = torch::empty({R, kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(out.data_ptr<float>(), lg, size_t(R) * kVocab * 4, cudaMemcpyDeviceToDevice, g_e->stream()));
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
  return out;
}

int drafter_of(const std::string& d) {
  if (d == "mtp") return kDraftMtp;
  if (d == "dflash") return kDraftDflash;
  if (d == "both") return kDraftBoth;
  qlog::fail("init", "drafter %s (mtp | dflash | both)", d.c_str());
  return 0;
}
// iface 1 init(cfg) → facts. cfg.draft: {kind (server/model.py DRAFTER), n (drafts a round)} — the drafter is made here
// (its caches are declared with the target's); None: no drafter. cfg.extra: draft_dir (the DFlash2 checkpoint),
// mtp_drafts (patch 3301: the MTP's own drafts a round beside the block drafter; none: 5). Kind "mtp" with patch 3301
// dflash2 on: the block drafter is loaded beside it (model/dfl_pick.cc; its files missing: the MTP alone). The
// pool (cfg.pool) is sized by kv_pool_init after the warm-up: nothing to do here.
int g_ndraft_facts = 0;
int g_kind = 0;  // init's drafter kind (draft_init checks its own against it)
py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != 2) qlog::fail("init", "world %d: GLM-5.3-Flash's engine runs on 2 ranks (server/model.py WORLDS)", k.world);
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.rank = k.rank, c.head_ip = k.head_ip, c.slots = k.slots, c.ctx = k.ctx;
  c.max_rows = k.max_rows, c.logit_rows = std::max(k.logit_rows, k.slots), c.port = k.port, c.mtp = k.draft;
  c.ndraft = k.draft ? k.draft_n : 1;  // drafts a round (server/model.py DRAFTS; the drafter and core/spec are sized by it)
  c.drafter = g_kind = drafter_of(k.draft ? k.draft_kind : std::string("mtp")), c.draft_dir = k.get("draft_dir");
  // P3301: the block drafter beside the MTP, one a sequence a round — asked here, decided by the engine where the
  // ranks agree (its files on every rank); mtp_drafts: the MTP's own count then (and for a larger n than it makes)
  c.pick = k.draft && c.drafter == kDraftMtp && patch::on(patch::dflash2);
  {
    const std::string m = k.get("mtp_drafts");
    c.mtp_ndraft = m.empty() ? 0 : std::atoi(m.c_str());
  }
  {
    py::gil_scoped_release nogil;
    g_e = std::make_unique<Engine>(c);
    samp_init(g_e->cfg().logit_rows);
    g_pen.assign(k.slots, PenSeen{nullptr, nullptr, nullptr});
  }
  g_ndraft_facts = !k.draft ? 0 : g_e->both() ? g_e->max_drafts() : g_e->drafter() == kDraftDflash ? g_e->dflash()->ndraft() : c.ndraft;
  return ifb::facts(k.world, kVocab, kMaxSeqRows, g_ndraft_facts);
}
void engine_close() {
  if (g_e) cudaStreamSynchronize(g_e->stream());
  g_vis.reset();
  g_sq.clear(), g_first.clear();
  g_spec.reset();
  samp_free();
  if (g_cat) cudaFree(g_cat), g_cat = nullptr;
  g_e.reset();
}

// the kind table above, per sequence: LAST / INJECT rows of a sequence of more than 16 rows → the prefill kernels, of
// ≤ 16 → the decode kernels (docs/iface.md §1.3: a row gets the bits of its sequence's step alone, whatever shares the
// step — server.prefill_pack's LAST step of several prompts). A step whose sequences take both, or whose decode rows
// pass kDecMaxRows, runs as engine steps of one kernel kind each (Grp: the sequences of one, in the step's order).
struct Grp {
  std::vector<int> b;
  bool pf = false;
};
std::vector<Grp> groups_of(int kind, const std::vector<int>& ss) {
  const int B = int(ss.size()) - 1;
  if (kind == kPrompt) return {Grp{{}, true}};
  if (kind != kLast && kind != kInject) return {Grp{{}, false}};
  Grp pf{{}, true};
  std::vector<Grp> dec(1);
  int big = 0, rows = 0;
  for (int b = 0; b < B; b++) {
    const int n = ss[b + 1] - ss[b];
    if (n > 16) {
      pf.b.push_back(b), big++;
      continue;
    }
    if (rows + n > kDecMaxRows) dec.push_back(Grp{}), rows = 0;
    dec.back().b.push_back(b), rows += n;
  }
  if (big == B) return {Grp{{}, true}};
  if (!big && dec.size() == 1) return {Grp{{}, false}};
  std::vector<Grp> g;
  if (big) g.push_back(pf);
  for (auto& d : dec)
    if (!d.b.empty()) g.push_back(d);
  return g;
}
// one step by the kind table → the engine's logit rows (a split step: each sequence's last row, in its order)
const float* step_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows,
                    const std::vector<int>& next) {
  const auto G = groups_of(kind, ss);
  if (G.size() == 1) {
    g_e->next_after = next;
    g_e->next_kind = kind;  // (P4004: prompt rows or not)
    return g_e->step(ids, pos, slot, ss, all_logits, rows, G[0].pf, kind == kVerify);
  }
  if (all_logits || !rows.empty()) qlog::fail("step", "a step split by kernels gives each sequence's last row only");
  if (!g_cat) CUDA_CHECK(cudaMalloc(&g_cat, size_t(g_e->cfg().slots) * kVocab * 4));
  for (const Grp& g : G) {
    std::vector<int> gi, gp, gs, gss{0}, gn;
    for (int b : g.b) {
      gi.insert(gi.end(), ids.begin() + ss[b], ids.begin() + ss[b + 1]);
      gp.insert(gp.end(), pos.begin() + ss[b], pos.begin() + ss[b + 1]);
      gs.push_back(slot[b]), gss.push_back(int(gi.size()));
      if (!next.empty()) gn.push_back(next.at(b));
    }
    g_e->next_after = gn;
    g_e->next_kind = kind;
    const float* lg = g_e->step(gi, gp, gs, gss, false, {}, g.pf, false);
    for (size_t j = 0; j < g.b.size(); j++)
      CUDA_CHECK(cudaMemcpyAsync(g_cat + size_t(g.b[j]) * kVocab, lg + j * size_t(kVocab), size_t(kVocab) * 4,
                                 cudaMemcpyDeviceToDevice, g_e->stream()));
  }
  g_e->put_logits(g_cat, int(slot.size()));
  return g_e->step_logits();
}
torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows,
                   const std::vector<int>& next) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  const float* lg = step_k(kind, ids, pos, slot, ss, all_logits, rows, next);
  return rows_out(lg, g_e->logit_rows_last());
}
void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>& next) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  g_e->next_after = next;
  g_e->next_kind = kind;
  g_e->no_logits = patch::on(patch::fill_nologits);  // P4006 (iface: a fill has no logits)
  g_e->step(ids, pos, slot, ss, false, {}, true, false);
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
}

std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p,
                     const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                     const std::vector<double>& freq, const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  if (B > g_s.cap) qlog::fail("run", "%d sequences > %d", B, g_s.cap);
  cudaStream_t s = g_e->stream();
  float* lg = const_cast<float*>(step_k(kind, ids, pos, slot, ss, false, {}, {}));  // (each sequence's last row)
  std::vector<float> t(B), tp(B), mp(B);
  std::vector<uint64_t> sd(B), ct(B);
  std::vector<PenSeq> pq(B);
  bool pen = false;
  for (int b = 0; b < B; b++) {
    t[b] = float(temp[b]), tp[b] = float(top_p[b]), mp[b] = float(min_p[b]);
    sd[b] = uint64_t(seed[b]), ct[b] = uint64_t(ctr[b]);
    const bool on = rep[b] != 1.0 || freq[b] != 0.0 || pres[b] != 0.0;
    if (on && !g_pen.at(slot[b]).cnt) qlog::fail("run", "slot %d: penalties without pen_begin", slot[b]);
    pq[b] = PenSeq{on ? g_pen[slot[b]] : PenSeen{nullptr, nullptr, nullptr}, float(rep[b]), float(freq[b]),
                   float(pres[b])};
    pen |= on;
  }
  CUDA_CHECK(cudaMemcpyAsync(g_s.temp, t.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.top_p, tp.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.min_p, mp.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.top_k, top_k.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.ctr, ct.data(), B * 8, cudaMemcpyHostToDevice, s));
  if (pen) {
    CUDA_CHECK(cudaMemcpyAsync(g_s.seqs, pq.data(), B * sizeof(PenSeq), cudaMemcpyHostToDevice, s));
    penalize_rows(lg, kVocab, 0, kVocab, kVocab, B, g_s.start, nullptr, nullptr, B, g_s.seqs, s);
  }
  sample_rows(lg, B, kVocab, g_s.temp, g_s.top_k, g_s.top_p, g_s.min_p, g_s.seed, g_s.ctr, g_s.tok, g_s.prob, s);
  if (pen) penalty_add(g_s.seqs, B, g_s.tok, g_s.start, nullptr, nullptr, kVocab, s);
  std::vector<int> out(B);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), g_s.tok, B * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return out;
}
void pen_begin(int slot, const std::vector<int>& prompt) {
  auto& p = g_pen.at(slot);
  if (!p.cnt) p = PenSeen{dalloc<uint32_t>(kVocab), dalloc<int>(kVocab), dalloc<int>(1)};
  cudaStream_t s = g_e->stream();
  penalty_reset(p, kVocab, s);
  if (!prompt.empty()) penalty_prompt(p, dev_ids(prompt, s), int(prompt.size()), kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}
void pen_add(int slot, const std::vector<int>& toks) {
  auto& p = g_pen.at(slot);
  if (!p.cnt || toks.empty()) return;
  cudaStream_t s = g_e->stream();
  PenSeq q{p, 1.f, 0.f, 0.f};
  PenSeq* dq = dalloc<PenSeq>(1);
  int* st = dalloc<int>(2);
  const int h[2] = {0, int(toks.size())};
  CUDA_CHECK(cudaMemcpyAsync(dq, &q, sizeof q, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(st, h, 8, cudaMemcpyHostToDevice, s));
  penalty_add(dq, 1, dev_ids(toks, s), st, nullptr, nullptr, kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(dq), cudaFree(st);
}

// ---- speculative rounds (core/spec + the model's target) --------------------------------------------------------
void draft_make() {
  const EngineCfg& c = g_e->cfg();
  // core/spec's q rows are [slots][drafts a round][vocab] of the drafter that drafts
  // (P3301, both drafters: the longer one's — the DFlash2 block)
  const int nd = g_e->both() ? g_e->max_drafts() : g_e->drafter() == kDraftDflash ? g_e->dflash()->ndraft() : c.ndraft;
  g_spec = std::make_unique<Spec>(c.slots, c.logit_rows, std::max(1, nd), kVocab, g_e->stream());
  g_e->spec = g_spec.get();
  g_tg = g_e->target();
  auto verify = g_tg.verify;
  g_tg.verify = [verify](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                         const std::vector<int>& ss, bool copy) {
    const float* lg = verify(ids, pos, sl, ss, copy);
    g_last_verify = lg, g_last_verify_rows = int(ids.size());
    return lg;
  };
  auto dr = g_tg.draft;
  g_tg.draft = [dr](const std::vector<SpecSeq*>& q) {
    dr(q);
    dcap(q);
  };
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) {
  std::vector<SpecSeq*> v;
  for (int s : slots) {
    auto it = g_sq.find(s);
    if (it == g_sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
// the first token from logit row lrow of the last step (the slot's prompt end), then the drafts (draft false: the slot is
// marked and the caller's spec_draft makes them — server.prefill_gather_ms, a packed LAST step's sequences)
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  if (!g_spec) draft_make();
  g_first.erase(slot);
  SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k, q.top_p = float(top_p);
  q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  q.pos = int(g_e->history(slot));
  if (rep != 1.0 || freq != 0.0 || pres != 0.0) {
    if (!g_pen.at(slot).cnt) qlog::fail("spec", "slot %d: penalties without pen_begin", slot);
    q.pen = g_pen[slot];
  }
  g_sq[slot] = q;
  SpecSeq& r = g_sq[slot];
  if (lrow < 0 || lrow >= g_e->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, g_e->logit_rows_last());
  // (the last step's logits buffer: row lrow; Spec::first may penalise it in place)
  float* row = const_cast<float*>(g_e->step_logits()) + size_t(lrow) * kVocab;
  const int tok = g_spec->first(r, row);
  r.src_ok = true;
  g_e->pick_begin(slot, !(temp > 0.0));  // P3302: a new reply — the chooser starts over (nothing without both drafters)
  if (draft) g_e->draft_held({&r}), dcap({&r});
  else g_first.insert(slot);
  return tok;
}
// drafts from the kept source (iface spec_draft): the slots spec_begin marked (their first drafts) from their held prompt
// rows ONE AT A TIME — each as spec_begin(draft true) makes it, so a packed LAST step's first drafts are the ones each
// prompt gets read alone (several in one draft call would be a shared round: P3310's form with both drafters; the MTP
// alone would take the last verify's rows); the others (after spec_copy) from the last commit's kept rows — first, while
// those rows are the engine's (a held-row draft replaces them)
void spec_draft(const std::vector<int>& slots) {
  if (!g_spec) draft_make();
  std::vector<SpecSeq*> kept, held;
  for (SpecSeq* q : seqs_of(slots)) (g_first.erase(q->slot) ? held : kept).push_back(q);
  if (!kept.empty()) g_tg.draft(kept);
  for (SpecSeq* q : held) g_e->draft_held({q}), dcap({q});
}
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  if (!g_spec) draft_make();
  auto v = seqs_of(slots);
  for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps.empty() ? 0 : caps.at(i);
  return g_spec->round(g_tg, v, draft_next, false, 0.f);
}
// *opt* decode.copy_shared (P168 copy drafts in shared rounds): spec_round with copies[i] (not empty) verified in place
// of sequence i's drafts — accepted as a greedy draft (a one-hot q: greedy sequences keep plain decoding's tokens,
// sampled ones its distribution), no q probabilities, ≤ kMaxSeqRows − 1 tokens (the KDA records / indexer ring: the
// rows of one sequence a verify may roll back) and ≤ cap − 1; the round drafts every sequence's next drafts as spec_round
// does. A copying sequence's round is not its drafter's round (Engine::copy_round: the chooser's book skips it)
std::vector<std::vector<int>> spec_round_copy(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps,
                                              const std::vector<std::vector<int>>& copies) {
  if (!patch::on(patch::copy_draft)) qlog::fail("spec", "spec_round_copy with P168 copy_draft off");
  if (!g_spec) draft_make();
  if (copies.size() != slots.size()) qlog::fail("spec", "spec_round_copy: %zu copies for %zu slots", copies.size(), slots.size());
  auto v = seqs_of(slots);
  long rows = 0;
  for (size_t i = 0; i < v.size(); i++) {
    SpecSeq& q = *v[i];
    if (!copies[i].empty()) {
      if (g_spec->gm_on(q.slot)) qlog::fail("spec", "spec_round_copy: slot %d is constrained (P808)", q.slot);
      if (int(copies[i].size()) > kMaxSeqRows - 1)
        qlog::fail("spec", "spec_round_copy: %zu copied tokens > %d (a verify's rows of one sequence)", copies[i].size(),
                   kMaxSeqRows - 1);
      if (i < caps.size() && caps[i] > 0 && int(copies[i].size()) > caps[i] - 1)
        qlog::fail("spec", "spec_round_copy: %zu copied tokens, cap %d", copies[i].size(), caps[i]);
      q.drafts = copies[i], q.conf.clear(), q.qp.clear(), q.src_ok = true;
      g_spec->qd.at(q.slot) = Spec::QDraw{};  // (one-hot q: not drawn)
      g_e->copy_round(q.slot);
    }
    rows += 1 + long(q.drafts.size());
  }
  if (rows > g_e->cfg().logit_rows) qlog::fail("spec", "spec_round_copy: %ld rows > logit_rows %d", rows, g_e->cfg().logit_rows);
  return spec_round(slots, draft_next, caps);
}
std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  if (g_e->both()) {  // P3301: the sequence-rounds, rows and tokens by drafter, the chooser's probes
    std::map<std::string, double> m{{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit},
                                    {"ms_draft", s.ms_draft}, {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)},
                                    {"rows", double(s.rows)}, {"verified", double(s.verified)},
                                    {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
    for (const auto& [k, v] : g_e->pick_stats(reset)) m[k] = v;
    return m;
  }
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}

// ---- the drafter choice (tests: an engine made with drafter "both"; MTP keeps its init ndraft) ---------------------
void drafter_use(const std::string& d, int ndraft) {
  g_sq.clear(), g_first.clear();
  const int k = drafter_of(d);
  g_e->use_drafter(k);
  g_dcap = 0;
  if (k == kDraftDflash) {
    g_e->dflash()->set_ndraft(ndraft);
  } else {  // fewer than its init count: the chain's first ndraft steps (Mtp::t_nd), the rest dropped before the verify
    if (ndraft < 1 || ndraft > g_e->cfg().ndraft)
      qlog::fail("drafter_use", "mtp drafts %d (init %d)", ndraft, g_e->cfg().ndraft);
    g_e->mtp()->t_nd(ndraft);
    if (ndraft < g_e->cfg().ndraft) g_dcap = ndraft;
  }
  draft_make();
}
// iface 1 draft_init(kind, args) → facts: kind must be the drafter init made (cfg.draft.kind); GLM takes no args (P684's
// thresholds: XX_SPEC_TH, core/spec)
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!g_e->cfg().mtp) qlog::fail("draft_init", "no drafter: init's cfg.draft was None");
  if (drafter_of(kind) != g_kind)
    qlog::fail("draft_init", "drafter %s, init made %s", kind.c_str(), g_kind == kDraftDflash ? "dflash" : g_kind == kDraftBoth ? "both" : "mtp");
  if (py::len(args)) qlog::fail("draft_init", "GLM's drafter takes no args (%d given)", int(py::len(args)));
  {
    py::gil_scoped_release nogil;
    draft_make();
  }
  py::dict f;
  f["drafts"] = g_ndraft_facts;
  return f;
}
torch::Tensor dev_bf16(const bf16* p, long rows, long cols) {
  auto out = torch::empty({rows, cols}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), p, size_t(rows) * cols * 2, cudaMemcpyDeviceToDevice, g_e->stream()));
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
  return out;
}
// the DFlash2 drafter's last draft() (B sequences, N drafts): what=out → [B·(N+1)][4096] bf16, ids → [B·N][16] int32,
// unary → [B·N][16] fp32, scores → [B·N][16][16] fp32; aux → the last step's aux rows [rows][5·4096] bf16
torch::Tensor dfl_t(const std::string& what, int B, int N, int rows) {
  Dflash* d = g_e->dflash();
  TORCH_CHECK(d, "dfl_t: no DFlash2 drafter");
  cudaStream_t s = g_e->stream();
  auto cp = [&](const void* p, std::vector<int64_t> sh, torch::Dtype dt, size_t bytes) {
    auto out = torch::empty(sh, torch::dtype(dt).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), p, bytes, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
  };
  if (what == "out") return dev_bf16(d->t_out(), long(B) * (N + 1), 4096);
  if (what == "ids") return cp(d->t_ids(), {B * N, 16}, torch::kInt32, size_t(B) * N * 16 * 4);
  if (what == "unary") return cp(d->t_unary(), {B * N, 16}, torch::kFloat32, size_t(B) * N * 16 * 4);
  if (what == "scores") return cp(d->t_scores(), {B * N, 16, 16}, torch::kFloat32, size_t(B) * N * 256 * 4);
  if (what == "aux") return dev_bf16(g_e->aux(), rows, long(kDflAux) * 4096);
  TORCH_CHECK(false, "dfl_t: ", what);
  return {};
}

// ---- vision (model/vision.h; server/media.py feed): the tower's embeddings into a prompt step's image / video rows -----
void vision_init() {  // server/model.py INIT_CALLS (both ranks, before the KV pool: its workspaces are counted)
  VisionCfg c;
  c.stage_rows = g_e->cfg().max_rows;  // a prompt step's rows
  if (!g_vis) g_vis = std::make_unique<Vision>(g_e->weights(), g_e->stream(), c);
}
// patches uint8 [P, 1176] (cpu), grids [[t, h, w]] → the tower's out() [P/4][4096] (rank 0, called directly)
void vision_encode(torch::Tensor patches, const std::vector<std::vector<int64_t>>& grids) {
  TORCH_CHECK(g_vis && g_vis->on(), "vision: this rank holds no tower (vision_init on rank 0)");
  TORCH_CHECK(patches.device().is_cpu() && patches.dtype() == torch::kUInt8 && patches.dim() == 2 &&
              patches.size(1) == vis::kPatch, "vision: patches uint8 [P, 1176] on the cpu");
  patches = patches.contiguous();
  std::vector<VisGrid> g;
  for (auto& x : grids) {
    TORCH_CHECK(x.size() == 3, "vision: a grid is (t, h, w)");
    g.push_back(VisGrid{int(x[0]), int(x[1]), int(x[2])});
  }
  g_vis->encode(patches.data_ptr<uint8_t>(), g);
}
void vision_stage(int r0, int n, int d0) {  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n)
  TORCH_CHECK(g_vis && g_vis->on(), "vision: this rank holds no tower");
  g_vis->stage(r0, n, d0);
}
// the next step's given rows (both ranks: the server mirrors it): the staging rows in order on rank 0, zeros on rank 1
void set_input_embeds(const std::vector<int>& rows) {
  g_e->set_input_embeds(rows, g_vis && g_vis->on() ? g_vis->staging() : nullptr);
}
torch::Tensor vision_rows(bool staging, int n) {  // tests: the first n rows of out() or of the staging rows
  TORCH_CHECK(g_vis && g_vis->on(), "vision: this rank holds no tower");
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
  auto t = torch::empty({n, vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(t.data_ptr(), staging ? g_vis->staging() : g_vis->out(), t.numel() * 2,
                        cudaMemcpyDeviceToDevice));
  return t;
}

// ---- tests --------------------------------------------------------------------------------------------------------
py::dict taps() {
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
  py::dict d;
  for (const auto& [n, v] : g_e->taps()) {
    const std::string& name = n;
    auto dt = torch::kBFloat16;
    if (name.find(".post") != std::string::npos || name.find(".comb") != std::string::npos ||
        name.find("moe.w") != std::string::npos)
      dt = torch::kFloat32;
    if (name.find("moe.ids") != std::string::npos || name.find("idx.cnt") != std::string::npos) dt = torch::kInt32;
    auto t = torch::empty(v.second, torch::dtype(dt).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), v.first, t.numel() * t.element_size(), cudaMemcpyDeviceToDevice));
    d[py::str(name)] = t;
  }
  return d;
}
std::vector<double> mem_free() {  // MemFree GiB of every rank (every rank calls it)
  const auto h = g_e->mem_free_gib();
  return std::vector<double>(h.begin(), h.end());
}
std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));  // (reads the dict with the GIL, releases it around the load)
  m.def("drafter_use", &drafter_use, nogil());
  m.def("drafter", []() { return g_e->drafter() == kDraftDflash ? std::string("dflash") : std::string("mtp"); });
  m.def("dfl_t", &dfl_t, py::arg("what"), py::arg("B") = 1, py::arg("N") = 7, py::arg("rows") = 0, nogil());
  m.def("dfl_head", [](bool nv) { g_e->dflash()->t_head(nv); });
  m.def("dfl_w4", [](bool on) { g_e->dflash()->t_w4(on); });
  m.def("dfl_ms", []() { return g_e->dflash() ? g_e->dflash()->t_last_ms() : 0.0; });
  // P3301 tests (engine/tests/conc_prof.py 'dfl='): −1 the chooser, 0 every sequence the MTP, 1 DFlash2 — between
  // replies (both ranks); dfl_both: both drafters are loaded
  m.def("dfl_force", [](int f) { g_e->dfl_force(f); }, nogil());
  m.def("dfl_both", []() { return g_e->both(); });
  // P3309 / P3310 tests (test_dflash.py gdr): one slot on one drafter (−1 the chooser); a slot's next draft calls
  // scripted (drafter 0 / 1, drafts each — a replay of another run's trace); the (drafter, drafts) of the slot's draft
  // calls since its reply began
  m.def("dfl_force_slot", [](int s, int f) { g_e->dfl_force_slot(s, f); });
  m.def("pick_script", [](int s, const std::vector<int>& d, const std::vector<int>& n) { g_e->pick_script(s, d, n); });
  m.def("pick_trace", [](int s) { return g_e->pick_trace(s); });
  // P3303 tests (conc_prof.py 'dth='): the block drafter's stopping thresholds of drafts 2, 3, … (sampled and greedy
  // alike; empty: keep) → the ones in effect (both ranks: the same values, or the ranks' rounds part)
  m.def("dfl_th", [](const std::vector<double>& th) {
    SpecRule& r = g_e->dfl_rule();
    for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = r.thg[i + 2] = float(th[i]);
    std::vector<double> out;
    for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.thg[i]);
    return out;
  }, py::arg("th") = std::vector<double>{});
  // each draft's own q probability of the slot's drafts in hand (the stopping rule's input; empty without a rule)
  m.def("spec_qp", [](int s) { return g_sq.at(s).qp; });
  m.def("dfl_mem", []() {  // (weights, work buffers) bytes of the DFlash2 drafter on this rank
    Dflash* d = g_e->dflash();
    return std::vector<double>{d ? double(d->weight_bytes()) : 0.0, d ? double(d->work_bytes()) : 0.0};
  });
  m.def("mtp_mem", []() {
    Mtp* d = g_e->mtp();
    return std::vector<double>{d ? double(d->weight_bytes()) : 0.0, d ? double(d->work_bytes()) : 0.0};
  });
  m.def("close", &engine_close, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{}, py::arg("next") = std::vector<int>{}, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());  m.def("verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) {
    return rows_out(g_e->step(ids, pos, slot, ss, true, {}, false, true), g_e->logit_rows_last());
  }, nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { g_e->commit(slots, keep); }, nogil());
  m.def("run", &run, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("temp"), py::arg("top_k"), py::arg("top_p"), py::arg("min_p"), py::arg("seed"), py::arg("ctr"),
        py::arg("rep"), py::arg("freq"), py::arg("pres"), nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return g_e->prompt_lp(row0, t, top); });
  m.def("reset", [](int s) { g_sq.erase(s), g_first.erase(s), g_e->reset(s); }, nogil());
  m.def("history", [](int s) { return g_e->history(s); });
  m.def("set_history", [](int s, long n) { g_e->set_history(s, n); }, nogil());
  m.def("draft_init", &draft_init, py::arg("kind"), py::arg("args"));  // (releases the GIL around the drafter's set-up)
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{},
        nogil());
  m.def("spec_round_copy", &spec_round_copy, py::arg("slots"), py::arg("draft_next"), py::arg("caps"), py::arg("copies"),
        nogil());
  m.def("spec_logits", []() { return rows_out(g_last_verify, g_last_verify_rows); }, nogil());
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  // the drafts each sequence of the last spec_round / spec_copy verified (its order; /metrics' num_drafts)
  m.def("spec_verified", []() { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // (the MTP has no confidence head: empty)
  // tests (test_dflash.py's P684 checks): P684 spec_adapt's rule (core/spec.h SpecRule; both ranks): th = [t2, t3, …]
  // (empty: keep), fixed drafts and solo sequences (≤ 0: keep) → the rule now as [fixed, solo, t2, t3, …]
  m.def("spec_rule", [](const std::vector<double>& th, int fixed, int solo) {
    if (!g_spec) draft_make();
    SpecRule& r = g_spec->rule;
    for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = float(th[i]);
    if (fixed > 0) r.fixed = fixed;
    if (solo > 0) r.solo = solo;
    std::vector<double> out{double(r.fixed), double(r.solo)};
    for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.th[i]);
    return out;
  }, py::arg("th") = std::vector<double>{}, py::arg("fixed") = 0, py::arg("solo") = 0);
  m.def("spec_last", [](int s, int tok) {
    auto& q = g_sq.at(s);
    q.last = tok, q.drafts.clear(), q.conf.clear(), q.qp.clear(), q.src_ok = false;
    g_first.erase(s);  // (its held row produced the replaced token: no first drafts from it)
  }, py::arg("slot"), py::arg("token"));
  m.def("spec_draft", &spec_draft, nogil());
  m.def("spec_copy", [](int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
    if (!g_spec) draft_make();
    auto v = seqs_of({slot});
    v[0]->cap = cap;
    return g_spec->copy(g_tg, *v[0], copy, follow, draft_next);
  }, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1, py::arg("draft_next") = true, nogil());
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return g_e->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = g_e->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s), g_first.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) { g_sq.erase(d), g_first.erase(d); return g_e->ckpt_share(d, id); }, nogil());
  m.def("ckpt_drop", [](int id) { g_e->ckpt_drop(id); }, nogil());
  m.def("ckpt_pos", [](int id) { return g_e->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return g_e->ckpt_slot(id); });
  m.def("ckpt_need", [](long q) { return g_e->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return g_e->ckpt_chunks(id); });
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  m.def("vision_init", &vision_init, nogil());
  m.def("vision_encode", &vision_encode, nogil());
  m.def("vision_stage", &vision_stage, nogil());
  m.def("set_input_embeds", &set_input_embeds, nogil());
  m.def("vision_rows", &vision_rows, py::arg("staging"), py::arg("n"));
  m.def("set_taps", [](bool on) { g_e->set_taps(on); });
  m.def("taps", &taps);
  m.def("info", [](bool full) { return g_e->plan_info(full); }, py::arg("full") = false);
  m.def("table", []() { return g_e->table(); });
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  m.def("patch_on", [](const std::string& n) { return patch::on(n); });
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("sync", []() {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) qlog::fail("engine", "sync: %s", cudaGetErrorString(e));
  }, nogil());
  m.def("prof", &prof);
  m.def("mem_free", &mem_free, nogil());
  // the server's call (server/main.py): kv_pool_init(memory_free_gib, kv_pool_gib, warm) — the pool takes min MemFree
  // of both nodes − reserve, at most max_gib (0: no cap); warm: (the workspaces are reserved at init: nothing to warm)
  m.def("kv_pool_init", [](double reserve, double max_gib, bool warm) {
    (void)warm;
    return g_e->kv_pool_init(reserve, max_gib);
  }, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", []() { return g_e->caches().pooled(); });
  m.def("kv_need", [](long t) { return g_e->kv_need(t); });
  m.def("kv_held", [](int s) { return g_e->kv_held(s); });
  m.def("kv_sole", [](int s) { return g_e->kv_sole(s); });
  m.def("kv_shared", [](long q) { return g_e->kv_shared(q); });
  m.def("kv_copies", [](long q) { return g_e->kv_copies(q); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
}
