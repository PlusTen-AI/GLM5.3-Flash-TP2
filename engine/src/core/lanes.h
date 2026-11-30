// lanes.h — a prefill chunk of one sequence in lanes: consecutive row ranges, each run as the sub-step a later chunk
// would be (its rows write their cache entries before the next lane attends), so a lane's collectives (asynchronous
// tickets on the comm stream, joined only where their rows are read) run under the other lanes' compute. Sequence
// parallel (SP): a replicated per-row projection computed by each rank for its half of every lane's rows, the halves
// all-gathered in place (the owner's bytes: the same rows on both ranks). The model keeps the per-layer phase order;
// this holds only the lane bounds and the gathers.
#pragma once
#include <cuda_runtime.h>

#include <initializer_list>
#include <utility>
#include <vector>

#include "core/comm.h"

namespace glm53f {

struct Lanes {
  std::vector<int> b;  // bounds [0 … n] (empty: no lanes)
  // lanes of ⌈M / want⌉ rows rounded up to a multiple of align; fewer than 2 lanes → none
  void plan(int M, int want, int align);
  void clear() { b.clear(); }
  bool empty() const { return b.empty(); }
  int n() const { return b.empty() ? 0 : int(b.size()) - 1; }
  int off(int k) const { return b[k]; }
  int rows(int k) const { return b[k + 1] - b[k]; }
  int half(int k) const { return rows(k) / 2; }
  size_t own(int k, int rank) const { return size_t(b[k]) + size_t(rank) * half(k); }  // this rank's first SP row
  bool even() const;  // every lane splits in two halves
};

// all-gather of a flat block of `bytes` per rank (as rows of ≤ 1 MiB), asynchronous: its ticket
int ag_flat_async(Comm& c, const void* send, void* recv, size_t bytes, cudaStream_t s);
// SP halves of lane k: per (buffer, bytes a row) rank r's rows own(k, r) … own(k, r) + half(k) − 1 all-gathered in place
int sp_gather(Comm& c, const Lanes& L, int k, int rank, std::initializer_list<std::pair<void*, int>> parts,
              cudaStream_t s);

}  // namespace glm53f
