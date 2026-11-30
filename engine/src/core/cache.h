// cache.h — the sequence caches by kind, on top of kv_pool (P125) — what every engine wrote by hand for its own caches
// (kv_ensure / kv_need / reset, P146's ckpt_move, P020's state commit), declared once:
//   positional rows   bytes per token per layer (MLA latent rows) — or pooled: one row per `ratio` tokens (an indexer's
//                     compressed keys); one VMM array per (kind, layer, slot), mapped from the pool as a sequence grows
//                     (+ `slack` positions: kernels may read a tile past a row's own position), unmapped at reset /
//                     restore; kernels see slot s's rows contiguous at base + s·stride (PosView), or — `page_rows` —
//                     through a page table (PageView: page g of slot s at table[s·pages + g], fixed at ready: the VMM
//                     ranges never move), the rows of a page at its base + r·row (or the kernel's own page layout);
//                     `split` 2: page g lives on rank g % 2 only (the indexer's position split: each rank maps its
//                     pages, ⌈pages / 2⌉ on both ranks so the pool counts the same on both)
//   workspaces        fixed buffers reserved at ready() (load), whatever the patch state: bytes a row × rows, one per
//                     stream that runs the kernel (a 1M-key prefill score workspace, mHC's rows) — before the pool takes
//                     the room left
//   state blobs       fixed bytes per sequence per layer (a linear-attention state S, a short-conv tail), cudaMalloc'd at
//                     ready(); for speculative rows either `spec_rows` pages more a slot — a verify writes the state
//                     after its row j into page after(s, j), commit(keep) makes the page after the kept rows live (no
//                     copy; rollback = keep 0) — or a record area (rec_rows × rec_bytes a slot: the verify's per-row
//                     records, commit stores how many to replay; the model's kernel replays them at the state's next use)
// Prefix checkpoints (P146, server ckpt_*): a checkpoint at history position q holds what is not one row per position —
// every state blob's live page and every pooled kind's open row (q % ratio ≠ 0: the row holding positions ⌊q/ratio⌋·ratio
// … q − 1, rewritten later by the continuation; a paged kind: that row's whole page, whatever its layout; a split kind
// counts it on both ranks, its owner copies it) — in pool chunks; restore puts them back and gives back the positional
// chunks past q (+ slack) and the slot's checkpoints past q; copy gives an empty slot another slot's checkpoint (its
// rows below q copied). Same rows, same bytes: the same bits as reading the prompt from 0.
// Pool accounting (server kvguard): need(tokens) — chunks one sequence of that many positions maps; held(slot) — its
// positional chunks; ckpt_need(q) / ckpt_held(slot) — a checkpoint's. reserve() throws KvFull ("KV pool full: …")
// before anything changed when the pool has too few. Without a pool (P125 off) the positional arrays are allocated
// whole at ready() and checkpoints are off.
// Unmapping synchronises the streams given to streams() first (no queued kernel still reads the chunks).
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/kv_pool.h"

namespace glm53f {

struct KvFull : std::runtime_error {
  int slot;
  KvFull(int s, const std::string& m) : std::runtime_error(m), slot(s) {}
};

// ---- what kernels receive -------------------------------------------------------------------------------------------
struct PosView {  // positional (pooled) rows of one layer: slot s, position p → its row
  uint8_t* base = nullptr;
  long long stride = 0;  // bytes between two slots' arrays
  int row = 0, ratio = 1;
  __host__ __device__ uint8_t* at(int s, long long p) const { return base + s * stride + (p / ratio) * row; }
};
struct PageView {  // paged rows of one layer: slot s, position p → entry e = p / ratio, page g = e / page_rows
  const uint8_t* const* table = nullptr;  // device [slots][pages]: page g's base (null: the peer's page, split 2)
  int pages = 0, page_rows = 0, row = 0, ratio = 1, split = 1, rank = 0;
  long long page_bytes = 0;
  __host__ __device__ bool own(long long p) const { return ((p / ratio) / page_rows) % split == rank; }
#ifdef __CUDACC__
  __device__ const uint8_t* page(int s, int g) const { return table[s * pages + g]; }
  __device__ const uint8_t* at(int s, long long p) const {
    const long long e = p / ratio;
    return table[s * pages + int(e / page_rows)] + (e % page_rows) * row;
  }
#endif
};
struct StateView {  // fixed state of one layer: slot s's page j at base + s·stride + j·bytes; live[s]: the state's page
  uint8_t* base = nullptr;
  long long stride = 0, bytes = 0;
  int pages = 1;
  const int* live = nullptr;  // device [slots] (all layers of the kind share it)
  __host__ __device__ uint8_t* page(int s, int j) const { return base + s * stride + j * bytes; }
#ifdef __CUDACC__
  __device__ uint8_t* cur(int s) const { return page(s, live[s]); }
  // a verify step: the state after its row j (j = 0: the first row) — the page commit(keep = j + 1) makes live
  __device__ uint8_t* after(int s, int j) const { return page(s, (live[s] + 1 + j) % pages); }
#endif
};
struct RecView {  // record mode: slot s's record j at base + s·stride + j·bytes; keep[s]: records to replay (device)
  uint8_t* base = nullptr;
  long long stride = 0, bytes = 0;
  int rows = 0;
  const int* keep = nullptr;
  __host__ __device__ uint8_t* at(int s, int j) const { return base + s * stride + j * bytes; }
};

class Caches {
 public:
  // slots, positions a slot holds at most (the context), slack positions mapped past a reservation, the pool (null:
  // P125 off), this rank (split kinds)
  Caches(int slots, long max_pos, long slack, KvPool* pool, int rank = 0);
  ~Caches();
  Caches(const Caches&) = delete;
  Caches& operator=(const Caches&) = delete;
  // kinds (before ready): → kind id; `layers` = how many layers have it (views by the kind's own layer index)
  // page_rows: rows a page (0: no page table); split 2: pages alternate between the two ranks
  int pos_kind(const std::string& name, size_t row_bytes, int layers, int ratio = 1, int page_rows = 0, int split = 1);
  int workspace(const std::string& name, size_t bytes_per_row, long rows, int streams = 1);
  int state_kind(const std::string& name, size_t bytes, int layers, int spec_rows = 0, size_t rec_bytes = 0,
                 int rec_rows = 0);
  void ready(cudaStream_t s);                        // address ranges / allocations, states zeroed
  void streams(std::vector<cudaStream_t> s) { st_ = std::move(s); }
  PosView pos(int kind, int layer) const;    // (not a split kind)
  PageView pages(int kind, int layer) const;  // (a paged kind)
  uint8_t* row_at(int kind, int layer, int slot, long pos) const;  // host: the row of a position (null: the peer's)
  uint8_t* ws(int id, int sid = 0) const;
  size_t ws_bytes() const;  // all workspaces
  StateView state(int kind, int layer) const;
  RecView rec(int kind, int layer) const;
  int slots() const { return S_; }

  // P125 pool accounting
  bool pooled() const { return pool_ != nullptr; }
  size_t need(long tokens) const;
  size_t held(int slot) const;
  size_t free_chunks() const { return pool_ ? pool_->free_chunks() : 0; }
  size_t total_chunks() const { return pool_ ? pool_->total_chunks() : 0; }
  long cover(int slot) const { return cover_.at(slot); }  // positions mapped
  // positions < end[b] of slot[b] mapped (+ slack); KvFull before anything changed when the pool has too few
  void reserve(const std::vector<int>& slot, const std::vector<long>& end, cudaStream_t s);
  // the slot starts over: positional chunks back, states zeroed (live page 0, no records), its checkpoints dropped
  void reset(int slot, cudaStream_t s);

  // speculative rows: per slot the rows kept of its last verify (≥ 1: the state after row keep − 1 becomes live;
  // 0: unchanged) — page kinds flip their live page, record kinds store keep for the replay
  void commit(const std::vector<int>& slot, const std::vector<int>& keep, cudaStream_t s);
  int live(int kind, int slot) const { return k_.at(kind).hlive.at(slot); }
  int rec_pending(int kind, int slot) const { return k_.at(kind).hkeep.at(slot); }
  void rec_applied(int kind, const std::vector<int>& slot);  // the model's kernel replayed (and zeroed) them
  // record kinds: replay the pending records of these slots now (the model's; before a checkpoint is taken)
  std::function<void(const std::vector<int>& slots, cudaStream_t s)> flush;

  // P146 prefix checkpoints (needs the pool and the patch)
  bool ckpt_on() const;
  void ckpt_init(int per_slot, cudaStream_t s);
  size_t ckpt_need(long q) const;
  size_t ckpt_held(int slot) const;
  bool ckpt_save(int slot, int k, long q, cudaStream_t s);           // false: the pool has too few chunks
  long ckpt_restore(int slot, int k, long hist, cudaStream_t s);     // → q, the slot's new history
  bool ckpt_copy(int dst, int src, int k, long src_hist, cudaStream_t s);  // false: too few chunks (nothing changed)
  void ckpt_drop(int slot, int k);
  long ckpt_pos(int slot, int k) const { return ck_.at(slot).at(k).pos; }

 private:
  struct Kind {
    std::string name;
    bool state;
    size_t row;  // pos: bytes a row · state: bytes a page
    int layers, ratio = 1, pages = 1, rec_rows = 0;
    size_t rec_bytes = 0;
    int page_rows = 0, split = 1, npages = 0;  // paged kinds: rows a page, split, pages a slot (the table's width)
    std::vector<const uint8_t**> table;       // paged kinds: device [slots][npages] per layer
    std::vector<int> arr;          // pos (pool): per layer the first array of its slot group
    std::vector<uint8_t*> mem;     // pos (no pool) / state: per layer
    std::vector<uint8_t*> recm;    // record areas per layer
    long long stride = 0, rstride = 0;
    int* dlive = nullptr;          // state: device [slots]
    int* dkeep = nullptr;          // record kinds: device [slots]
    std::vector<int> hlive, hkeep;
  };
  struct Ws {
    std::string name;
    size_t bytes;
    int streams;
    uint8_t* p = nullptr;
  };
  struct Ck {
    int id = -1;
    long pos = -1;
  };
  int S_;
  long max_pos_, slack_;
  KvPool* pool_;
  int rank_;
  std::vector<Ws> ws_;
  bool ready_ = false;
  std::vector<Kind> k_;
  std::vector<long> cover_;
  std::vector<std::vector<Ck>> ck_;
  size_t ck_max_ = 0;
  std::vector<cudaStream_t> st_;
  long covered(long tokens) const { return std::min(max_pos_ + slack_, tokens + slack_); }
  size_t bytes(const Kind& k, long tokens) const;
  size_t open_bytes(const Kind& k) const { return k.page_rows ? size_t(k.page_rows) * k.row : k.row; }
  uint8_t* base(const Kind& k, int layer) const;
  uint8_t* open_at(const Kind& k, int layer, int slot, long q) const;  // the open row's (page's) bytes; null: the peer's
  size_t ckpt_bytes(long q) const;
  void sync();
  void move(int slot, long q, uint8_t* ck, bool save, cudaStream_t s);
  void upload(Kind& k, cudaStream_t s);
};

}  // namespace glm53f
