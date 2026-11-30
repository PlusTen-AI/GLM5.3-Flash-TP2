// cache.cc — the sequence caches by kind (contract: cache.h).
#include "core/cache.h"

#include <cstdio>
#include <cstring>

#include "core/log.h"
#include "model/patches.h"

namespace glm53f {

namespace {
constexpr size_t kAlign = 256;
size_t up(size_t n, size_t a) { return (n + a - 1) / a * a; }
}  // namespace

Caches::Caches(int slots, long max_pos, long slack, KvPool* pool, int rank)
    : S_(slots), max_pos_(max_pos), slack_(slack), pool_(pool), rank_(rank), cover_(slots, 0) {
  if (slots < 1 || max_pos < 1 || slack < 0) qlog::fail("cache", "%d slots, %ld positions, slack %ld", slots, max_pos, slack);
}

Caches::~Caches() {
  if (ready_) cudaDeviceSynchronize();
  for (auto& k : k_) {
    if (!pool_ || k.state)
      for (auto* p : k.mem) cudaFree(p);
    for (auto* p : k.recm) cudaFree(p);
    for (auto* t : k.table) cudaFree(t);
    cudaFree(k.dlive), cudaFree(k.dkeep);
  }
  for (auto& w : ws_) cudaFree(w.p);
  // (pool arrays: unmapped by the pool's destructor)
}

int Caches::pos_kind(const std::string& name, size_t row_bytes, int layers, int ratio, int page_rows, int split) {
  if (ready_ || !row_bytes || layers < 1 || ratio < 1 || page_rows < 0 || split < 1 || split > 2 ||
      (split == 2 && !page_rows) || (page_rows && (size_t(page_rows) * row_bytes) % 16))
    qlog::fail("cache", "pos kind %s", name.c_str());
  Kind k{name, false, row_bytes, layers, ratio};
  k.page_rows = page_rows, k.split = split;
  k_.push_back(std::move(k));
  return int(k_.size()) - 1;
}

int Caches::workspace(const std::string& name, size_t bytes_per_row, long rows, int streams) {
  if (ready_ || !bytes_per_row || rows < 1 || streams < 1) qlog::fail("cache", "workspace %s", name.c_str());
  ws_.push_back(Ws{name, up(bytes_per_row * size_t(rows), kAlign), streams});
  return int(ws_.size()) - 1;
}
uint8_t* Caches::ws(int id, int sid) const {
  const Ws& w = ws_.at(id);
  if (!ready_ || sid < 0 || sid >= w.streams) qlog::fail("cache", "workspace %s stream %d", w.name.c_str(), sid);
  return w.p + size_t(sid) * w.bytes;
}
size_t Caches::ws_bytes() const {
  size_t n = 0;
  for (const auto& w : ws_) n += w.bytes * w.streams;
  return n;
}

int Caches::state_kind(const std::string& name, size_t bytes, int layers, int spec_rows, size_t rec_bytes, int rec_rows) {
  if (ready_ || !bytes || layers < 1 || spec_rows < 0 || (rec_rows > 0) != (rec_bytes > 0) || (spec_rows && rec_rows))
    qlog::fail("cache", "state kind %s", name.c_str());
  Kind k{name, true, up(bytes, kAlign), layers, 1, 1 + spec_rows, rec_rows, up(rec_bytes, kAlign)};
  k_.push_back(std::move(k));
  return int(k_.size()) - 1;
}

size_t Caches::bytes(const Kind& k, long tokens) const {  // this rank's bytes of a slot holding `tokens` positions
  const long e = (covered(tokens) + k.ratio - 1) / k.ratio;
  if (!k.page_rows) return size_t(e) * k.row;
  const long g = (e + k.page_rows - 1) / k.page_rows;  // pages; split: ⌈g / 2⌉ on both ranks (the same pool counts)
  return size_t((g + k.split - 1) / k.split) * k.page_rows * k.row;
}
uint8_t* Caches::base(const Kind& k, int layer) const {
  return pool_ ? static_cast<uint8_t*>(pool_->ptr(k.arr.at(layer))) : k.mem.at(layer);
}

void Caches::ready(cudaStream_t s) {
  if (ready_) return;
  for (auto& k : k_) {
    if (!k.state) {
      size_t most = bytes(k, max_pos_);
      if (pool_ && k.page_rows) {  // the slot stride a whole number of pages (kernels index slot · pages · page bytes;
                                   // address range only — chunks are still mapped as the slot grows)
        const size_t pb = size_t(k.page_rows) * k.row;
        size_t c = KvPool::chunks_for(most);
        while ((c * KvPool::kChunk) % pb) c++;
        most = c * KvPool::kChunk;
      }
      if (pool_) {
        for (int L = 0; L < k.layers; L++) k.arr.push_back(pool_->add(most, S_));
        k.stride = (long long)(KvPool::chunks_for(most) * KvPool::kChunk);
      } else {  // P125 off: whole, zeroed
        k.stride = (long long)up(most, kAlign);
        for (int L = 0; L < k.layers; L++) {
          uint8_t* p = nullptr;
          CUDA_CHECK(cudaMalloc(&p, size_t(k.stride) * S_));
          CUDA_CHECK(cudaMemsetAsync(p, 0, size_t(k.stride) * S_, s));
          k.mem.push_back(p);
        }
      }
      continue;
    }
    k.stride = (long long)(k.row * k.pages);
    for (int L = 0; L < k.layers; L++) {
      uint8_t* p = nullptr;
      CUDA_CHECK(cudaMalloc(&p, size_t(k.stride) * S_));
      CUDA_CHECK(cudaMemsetAsync(p, 0, size_t(k.stride) * S_, s));
      k.mem.push_back(p);
      if (k.rec_rows) {
        k.rstride = (long long)(k.rec_bytes * k.rec_rows);
        uint8_t* r = nullptr;
        CUDA_CHECK(cudaMalloc(&r, size_t(k.rstride) * S_));
        CUDA_CHECK(cudaMemsetAsync(r, 0, size_t(k.rstride) * S_, s));
        k.recm.push_back(r);
      }
    }
    k.hlive.assign(S_, 0), k.hkeep.assign(S_, 0);
    CUDA_CHECK(cudaMalloc(&k.dlive, S_ * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&k.dkeep, S_ * sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(k.dlive, 0, S_ * sizeof(int), s));
    CUDA_CHECK(cudaMemsetAsync(k.dkeep, 0, S_ * sizeof(int), s));
  }
  for (auto& k : k_) {  // page tables: fixed addresses (VMM ranges reserved whole; the peer's pages null)
    if (k.state || !k.page_rows) continue;
    const long e = (max_pos_ + slack_ + k.ratio - 1) / k.ratio;
    k.npages = int((e + k.page_rows - 1) / k.page_rows);
    const size_t pb = size_t(k.page_rows) * k.row;
    for (int L = 0; L < k.layers; L++) {
      std::vector<const uint8_t*> t(size_t(S_) * k.npages, nullptr);
      for (int sl = 0; sl < S_; sl++)
        for (int g = 0; g < k.npages; g++)
          if (g % k.split == rank_) t[size_t(sl) * k.npages + g] = base(k, L) + size_t(k.stride) * sl + size_t(g / k.split) * pb;
      const uint8_t** d = nullptr;
      CUDA_CHECK(cudaMalloc(&d, t.size() * sizeof(void*)));
      CUDA_CHECK(cudaMemcpyAsync(d, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice, s));
      k.table.push_back(d);
    }
  }
  for (auto& w : ws_) {
    CUDA_CHECK(cudaMalloc(&w.p, w.bytes * w.streams));
    CUDA_CHECK(cudaMemsetAsync(w.p, 0, w.bytes * w.streams, s));
  }
  CUDA_CHECK(cudaStreamSynchronize(s));  // (the tables' host vectors go out of scope)
  ready_ = true;
}

PosView Caches::pos(int kind, int layer) const {
  const Kind& k = k_.at(kind);
  if (k.state || k.split > 1 || layer < 0 || layer >= k.layers)
    qlog::fail("cache", "pos view %s layer %d", k.name.c_str(), layer);
  return PosView{base(k, layer), k.stride, int(k.row), k.ratio};
}
PageView Caches::pages(int kind, int layer) const {
  const Kind& k = k_.at(kind);
  if (k.state || !k.page_rows || layer < 0 || layer >= k.layers)
    qlog::fail("cache", "page view %s layer %d", k.name.c_str(), layer);
  return PageView{k.table[layer], k.npages, k.page_rows, int(k.row), k.ratio, k.split, rank_,
                  (long long)k.page_rows * (long long)k.row};
}
uint8_t* Caches::row_at(int kind, int layer, int slot, long p) const {
  const Kind& k = k_.at(kind);
  if (k.state) qlog::fail("cache", "row_at: %s is a state", k.name.c_str());
  const long e = p / k.ratio;
  uint8_t* b = base(k, layer) + size_t(k.stride) * slot;
  if (!k.page_rows) return b + size_t(e) * k.row;
  const long g = e / k.page_rows;
  if (g % k.split != rank_) return nullptr;
  return b + size_t(g / k.split) * k.page_rows * k.row + size_t(e % k.page_rows) * k.row;
}
uint8_t* Caches::open_at(const Kind& k, int layer, int slot, long q) const {
  const long e = q / k.ratio;
  uint8_t* b = base(k, layer) + size_t(k.stride) * slot;
  if (!k.page_rows) return b + size_t(e) * k.row;
  const long g = e / k.page_rows;
  return g % k.split == rank_ ? b + size_t(g / k.split) * k.page_rows * k.row : nullptr;
}
StateView Caches::state(int kind, int layer) const {
  const Kind& k = k_.at(kind);
  if (!k.state || layer < 0 || layer >= k.layers) qlog::fail("cache", "state view %s layer %d", k.name.c_str(), layer);
  return StateView{k.mem[layer], k.stride, (long long)k.row, k.pages, k.dlive};
}
RecView Caches::rec(int kind, int layer) const {
  const Kind& k = k_.at(kind);
  if (!k.rec_rows || layer < 0 || layer >= k.layers) qlog::fail("cache", "record view %s layer %d", k.name.c_str(), layer);
  return RecView{k.recm[layer], k.rstride, (long long)k.rec_bytes, k.rec_rows, k.dkeep};
}

// ---- P125 -----------------------------------------------------------------------------------------------------------
size_t Caches::need(long tokens) const {
  size_t n = 0;
  if (pool_)
    for (const auto& k : k_)
      if (!k.state) n += size_t(k.layers) * KvPool::chunks_for(bytes(k, tokens));
  return n;
}

size_t Caches::held(int slot) const {
  size_t n = 0;
  if (pool_)
    for (const auto& k : k_)
      for (int a : k.arr) n += pool_->mapped(a + slot) / KvPool::kChunk;
  return n;
}

void Caches::reserve(const std::vector<int>& slot, const std::vector<long>& end, cudaStream_t s) {
  if (!pool_) return;
  size_t want = 0;  // count first: KvFull before anything is mapped
  for (size_t b = 0; b < slot.size(); b++) {
    const int sl = slot[b];
    if (covered(end[b]) <= cover_.at(sl)) continue;
    size_t n = 0;
    for (const auto& k : k_)
      for (int a : k.arr) {
        const size_t w = KvPool::chunks_for(bytes(k, end[b])), h = pool_->mapped(a + sl) / KvPool::kChunk;
        n += w > h ? w - h : 0;
      }
    if (want + n > pool_->free_chunks()) {
      char m[256];
      std::snprintf(m, sizeof m, "KV pool full: slot %d needs %zu more chunks for %ld tokens, %zu of %zu free%s", sl, n,
                    end[b], pool_->free_chunks() - want, pool_->total_chunks(),
                    want ? " after the step's other sequences" : "");
      qlog::warn("kv pool", "%s", m);
      throw KvFull(sl, m);
    }
    want += n;
  }
  for (size_t b = 0; b < slot.size(); b++) {
    const int sl = slot[b];
    const long c = covered(end[b]);
    if (c <= cover_[sl]) continue;
    for (const auto& k : k_)
      for (int a : k.arr)
        if (!pool_->grow(a + sl, bytes(k, end[b]), s)) qlog::fail("kv pool", "slot %d: no chunk left (counted before)", sl);
    cover_[sl] = c;
  }
}

void Caches::sync() {
  for (cudaStream_t s : st_) CUDA_CHECK(cudaStreamSynchronize(s));
}

void Caches::upload(Kind& k, cudaStream_t s) {  // (pageable source: staged at the call, so the vector may change after)
  CUDA_CHECK(cudaMemcpyAsync(k.dlive, k.hlive.data(), S_ * sizeof(int), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(k.dkeep, k.hkeep.data(), S_ * sizeof(int), cudaMemcpyHostToDevice, s));
}

void Caches::reset(int slot, cudaStream_t s) {
  sync();
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (pool_) {
    for (auto& k : k_)
      for (int a : k.arr) pool_->shrink(a + slot, 0);
    if (!ck_.empty())  // P146: the slot's checkpoints go with its caches
      for (auto& e : ck_[slot]) {
        if (e.id >= 0) pool_->shrink(e.id, 0);
        e.pos = -1;
      }
  } else {
    for (auto& k : k_)
      if (!k.state)
        for (auto* p : k.mem) CUDA_CHECK(cudaMemsetAsync(p + size_t(k.stride) * slot, 0, size_t(k.stride), s));
  }
  cover_[slot] = 0;
  for (auto& k : k_) {
    if (!k.state) continue;
    for (auto* p : k.mem) CUDA_CHECK(cudaMemsetAsync(p + size_t(k.stride) * slot, 0, size_t(k.stride), s));
    k.hlive[slot] = 0, k.hkeep[slot] = 0;
    upload(k, s);
  }
}

// ---- speculative rows -----------------------------------------------------------------------------------------------
void Caches::commit(const std::vector<int>& slot, const std::vector<int>& keep, cudaStream_t s) {
  for (auto& k : k_) {
    if (!k.state || (k.pages == 1 && !k.rec_rows)) continue;
    for (size_t b = 0; b < slot.size(); b++) {
      const int n = keep.at(b);
      if (n < 0 || n > std::max(k.pages - 1, k.rec_rows))
        qlog::fail("cache", "%s: slot %d keeps %d rows (≤ %d)", k.name.c_str(), slot[b], n, std::max(k.pages - 1, k.rec_rows));
      if (k.rec_rows) k.hkeep[slot[b]] = n;
      else if (n) k.hlive[slot[b]] = (k.hlive[slot[b]] + n) % k.pages;
    }
    upload(k, s);
  }
}

void Caches::rec_applied(int kind, const std::vector<int>& slot) {
  for (int sl : slot) k_.at(kind).hkeep.at(sl) = 0;
}

// ---- P146 -----------------------------------------------------------------------------------------------------------
bool Caches::ckpt_on() const { return pool_ && patch::on(patch::prefix_ckpt); }

size_t Caches::ckpt_bytes(long q) const {
  size_t n = 0;
  for (const auto& k : k_) {
    if (k.state) n += size_t(k.layers) * k.row;
    else if (k.ratio > 1 && q % k.ratio) n += size_t(k.layers) * open_bytes(k);
  }
  return n;
}
size_t Caches::ckpt_need(long q) const { return KvPool::chunks_for(ckpt_bytes(q)); }

size_t Caches::ckpt_held(int slot) const {
  size_t n = 0;
  if (!ck_.empty())
    for (const auto& e : ck_.at(slot))
      if (e.id >= 0) n += pool_->mapped(e.id) / KvPool::kChunk;
  return n;
}

void Caches::ckpt_init(int per_slot, cudaStream_t s) {
  if (!ckpt_on() || per_slot < 1) return;
  if (ck_.empty()) {  // address ranges only: an entry's chunks are mapped at its save
    ck_max_ = 0;
    for (const auto& k : k_)
      if (k.state || k.ratio > 1) ck_max_ += size_t(k.layers) * (k.state ? k.row : open_bytes(k));
    ck_.assign(S_, std::vector<Ck>(per_slot));
    if (ck_max_) {
      const int first = pool_->add(ck_max_, S_ * per_slot);
      for (int sl = 0; sl < S_; sl++)
        for (int j = 0; j < per_slot; j++) ck_[sl][j].id = first + sl * per_slot + j;
    }
  } else if (int(ck_[0].size()) != per_slot) {
    qlog::fail("ckpt", "%d entries a slot asked, %zu made", per_slot, ck_[0].size());
  }
  sync();
  CUDA_CHECK(cudaStreamSynchronize(s));
  for (auto& v : ck_)
    for (auto& e : v) {
      if (e.id >= 0) pool_->shrink(e.id, 0);
      e.pos = -1;
    }
}

// the checkpoint's bytes ⇄ the slot's live state pages and its pooled kinds' open rows
void Caches::move(int slot, long q, uint8_t* ck, bool save, cudaStream_t s) {
  auto cp = [&](uint8_t* c, uint8_t* live, size_t n) {
    CUDA_CHECK(cudaMemcpyAsync(save ? c : live, save ? live : c, n, cudaMemcpyDeviceToDevice, s));
  };
  size_t o = 0;
  for (auto& k : k_) {
    if (k.state) {
      for (int L = 0; L < k.layers; L++, o += k.row)
        cp(ck + o, k.mem[L] + size_t(k.stride) * slot + size_t(k.hlive[slot]) * k.row, k.row);
    } else if (k.ratio > 1 && q % k.ratio) {  // (a split kind: the owner copies, both count the bytes)
      for (int L = 0; L < k.layers; L++, o += open_bytes(k))
        if (uint8_t* p = open_at(k, L, slot, q)) cp(ck + o, p, open_bytes(k));
    }
  }
}

bool Caches::ckpt_save(int slot, int k, long q, cudaStream_t s) {
  auto& e = ck_.at(slot).at(k);
  // an entry still mapped for this checkpoint's bytes is overwritten in stream order, its chunks kept (no unmap / map /
  // access call a save: only a restore or a copy reads a checkpoint, both on this stream); else it starts over
  const size_t b = ckpt_bytes(q);
  if (e.pos >= 0 && (!b || pool_->mapped(e.id) < b)) ckpt_drop(slot, k);
  e.pos = -1;
  if (q < 1 || q > cover_.at(slot)) qlog::fail("ckpt", "slot %d at %ld: %ld positions mapped", slot, q, cover_[slot]);
  bool pend = false;  // record kinds: the checkpoint holds the state with the kept records replayed
  for (auto& x : k_) pend = pend || (x.rec_rows && x.hkeep[slot]);
  if (pend && !flush) qlog::fail("ckpt", "slot %d: records pending and no flush", slot);
  if (pend) flush({slot}, s);
  if (b) {
    const size_t have = pool_->mapped(e.id) / KvPool::kChunk, want = KvPool::chunks_for(b);
    if ((want > have && want - have > pool_->free_chunks()) || !pool_->grow(e.id, b, s)) return false;
    move(slot, q, static_cast<uint8_t*>(pool_->ptr(e.id)), true, s);
  }
  e.pos = q;
  return true;
}

long Caches::ckpt_restore(int slot, int k, long hist, cudaStream_t s) {
  auto& e = ck_.at(slot).at(k);
  const long q = e.pos;
  if (q < 0 || q > hist) qlog::fail("ckpt", "slot %d entry %d at %ld: history %ld", slot, k, q, hist);
  for (auto& x : k_)  // pending records belong to the state the checkpoint replaces: dropped, never replayed
    if (x.state && x.rec_rows && x.hkeep[slot]) x.hkeep[slot] = 0, upload(x, s);
  if (ckpt_bytes(q)) move(slot, q, static_cast<uint8_t*>(pool_->ptr(e.id)), false, s);
  sync();
  CUDA_CHECK(cudaStreamSynchronize(s));  // no queued kernel still uses the chunks unmapped below
  for (auto& x : ck_[slot])  // the slot rewrites its rows from q on
    if (x.pos > q) {
      if (x.id >= 0) pool_->shrink(x.id, 0);
      x.pos = -1;
    }
  for (auto& x : k_)
    for (int a : x.arr) pool_->shrink(a + slot, bytes(x, q));
  cover_[slot] = std::min(cover_[slot], covered(q));
  return q;
}

bool Caches::ckpt_copy(int dst, int src, int k, long src_hist, cudaStream_t s) {
  const auto& e = ck_.at(src).at(k);
  const long q = e.pos;
  if (dst == src || q < 0 || q > src_hist) qlog::fail("ckpt", "copy to slot %d from slot %d entry %d at %ld", dst, src, k, q);
  if (need(q) > pool_->free_chunks() + held(dst) + ckpt_held(dst)) return false;
  reset(dst, s);
  reserve({dst}, {q}, s);
  for (auto& x : k_)  // rows < q (+ the slack's, never read before rewritten)
    for (int a : x.arr)
      CUDA_CHECK(cudaMemcpyAsync(pool_->ptr(a + dst), pool_->ptr(a + src), bytes(x, q), cudaMemcpyDeviceToDevice, s));
  if (ckpt_bytes(q)) move(dst, q, static_cast<uint8_t*>(pool_->ptr(e.id)), false, s);
  return true;
}

void Caches::ckpt_drop(int slot, int k) {
  auto& e = ck_.at(slot).at(k);
  if (e.id >= 0 && pool_->mapped(e.id)) {
    sync();
    pool_->shrink(e.id, 0);
  }
  e.pos = -1;
}

}  // namespace glm53f
