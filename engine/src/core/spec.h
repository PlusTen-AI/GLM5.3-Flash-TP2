// spec.h — the verify / accept half of speculative decoding, model-free. A round verifies [last, drafts…] of every
// sequence in one target step, accepts by standard speculative sampling (kernels/sample spec_accept: greedy = argmax
// matching; temp > 0 with one-hot q for greedy drafts, or — prob drafts — the q rows the drafts were drawn from), keeps
// the accepted rows and drafts the next round. A copy round verifies caller-given tokens, each row drawn as plain
// decoding draws it. The model supplies the target (SpecTarget: cache room, the verify step, commit, the drafter); the
// drafter writes its drafts / confidences into SpecSeq and, for prob drafts, how each slot's drafts were drawn (qd)
// and their q rows (qs). Every collective-free host decision here is the same on all ranks (same inputs).
#pragma once
#include <cuda_runtime.h>

#include <functional>
#include <vector>

#include "kernels/sample/sample.h"

namespace glm53f {

// One sequence in speculative generation. pos = position of `last` (emitted, not yet through the target); drafts =
// the drafter's proposals for pos + 1 …; src_ok: the slot's kept draft source is the row that produced `last` (false:
// the next round verifies none). cap (> 0): emit at most cap tokens this round (verify at most cap − 1 drafts; prob
// drafts are all verified and the cap cuts the emitted tokens only — a verify length chosen from random drafts would
// bias them). Sampling as kernels/sample: temp 0 = greedy, top_k, top_p, min_p, penalties (target rows only; pen
// owned by the caller, cnt == null = off), seed (Philox key). conf: per draft a confidence logit (the drafter's head;
// empty without one) — read by a verify-length gate / the server only, never changes a token.
struct SpecSeq {
  int slot = 0, pos = 0, last = 0, cap = 0;
  float temp = 0.f, top_p = 1.f, min_p = 0.f;
  int top_k = 0;
  float rep = 1.f, freq = 0.f, pres = 0.f;
  PenSeen pen{nullptr, nullptr, nullptr};
  uint64_t seed = 0;
  bool src_ok = false;
  std::vector<int> drafts;
  std::vector<float> conf;
  bool penal() const { return pen.cnt && (rep != 1.f || freq != 0.f || pres != 0.f); }
};
// round wall time per phase (cudaEvents, ms summed over rounds): verify = the target step, accept = penalties +
// spec_accept, commit = history / rollback / draft source, draft = the drafter for the next round
struct SpecStats {
  double ms_verify = 0, ms_accept = 0, ms_commit = 0, ms_draft = 0;
  long rounds = 0, seqs = 0, rows = 0, verified = 0, accepted = 0, emitted = 0;
};

// what the round loop needs from the model
struct SpecTarget {
  // cache room for positions < end of each slot (throws before anything changed when there is none)
  std::function<void(const std::vector<int>& slot, const std::vector<long>& end)> reserve;
  // the target step over the rows (positions consecutive per sequence, all logits [M][V]); copy: a copy round
  std::function<const float*(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                             const std::vector<int>& ss, bool copy)> verify;
  // keep[b] of the n[b] verified rows of sequence b (positions p0[b] …): histories, caches, draft sources
  std::function<void(const std::vector<SpecSeq*>&, const std::vector<int>& p0, const std::vector<int>& n,
                     const std::vector<int>& keep)> commit;
  std::function<void(const std::vector<SpecSeq*>&)> draft;  // drafts at the new anchors
  std::function<void(const std::vector<int>&)> emitted;     // a sequence's emitted tokens (optional)
};

class Spec {
 public:
  // slots, rows (≥ every verify's rows), drafts per round at most, vocabulary, the stream
  Spec(int slots, int rows, int ndraft, int vocab, cudaStream_t s);
  ~Spec();
  // the first token from a logits row (penalties, then sampled with q's parameters, counter q.pos): sets q.last
  int first(SpecSeq& q, float* row);
  // one round of every sequence (gate_on: draft s verified only while Π_{j≤s} σ(conf_j) ≥ gate — a stopping time of
  // the drafts: exact for drawn and greedy drafts)
  std::vector<std::vector<int>> round(const SpecTarget& t, const std::vector<SpecSeq*>& seqs, bool draft_next,
                                      bool gate_on, float gate);
  // a copy round of one sequence: then the drafts unless every copied token and then `follow` (≥ 0) came out
  std::vector<int> copy(const SpecTarget& t, SpecSeq& q, const std::vector<int>& copy, int follow, bool draft_next);
  SpecStats stats;

  // prob drafts: per slot how its current drafts were drawn (prob: from q with these parameters), their q rows
  struct QDraw {
    bool prob = false;
    float t = 0.f, tp = 1.f, mp = 0.f;
    int tk = 0;
  };
  std::vector<QDraw> qd;
  float* qs = nullptr;  // [slots][ndraft][V] fp32 (allocated on first use: qs_alloc)
  void qs_alloc();

 private:
  int S_, LR_, ND_, V_;
  cudaStream_t s_;
  float *q_, *a_temp_, *a_topp_, *a_minp_, *s_prob_;
  int *a_topk_, *a_next_, *a_nacc_, *a_pst_, *a_qst_, *a_dr_, *a_ntok_;
  uint64_t *a_seed_, *a_ctr_;
  PenSeq* a_pen_;
  cudaEvent_t ev_[5];
  void time_round(int B, int M);
};

}  // namespace glm53f
