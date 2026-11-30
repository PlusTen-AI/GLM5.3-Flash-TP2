// mtp_test.cpp — tests/test_mtp.py: the MTP drafter (model/mtp.{h,cc}) on the real layer-45 weights.
//   pair: both ranks of TP2 on one GPU — two Mtp objects (rank 0 / 1 slices), two threads that take turns (one runs
//         host code at a time: no races in the kernels' one-time setups); a collective is done by the second rank to
//         reach it: an all-reduce = bf16(a + b) into both buffers, a row gather = both parts into both destinations
//         (the same bytes the RDMA transport leaves), the other stream waiting for it. Eager (no graphs).
//   solo: rank 0's half alone (timing): collectives stand-ins that cost nothing (all-reduce: none; gather: this rank's
//         part), drafts as CUDA graphs.
#include <torch/extension.h>

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/cache.h"
#include "core/log.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/stage.h"
#include "core/weights.h"
#include "kernels/gemm/gemm.h"
#include "kernels/misc/misc.h"
#include "model/mtp.h"

using namespace glm53f;

namespace {

constexpr int kV = 154880, kVH = 77440, kH = 4096;

// ---- two ranks on one GPU: turns + collectives --------------------------------------------------------------------
struct Hub {
  std::mutex m;
  std::condition_variable cv;
  int turn = 0;
  bool done[2] = {false, false};
  struct Post {
    int kind = 0;  // 1 all-reduce bf16, 2 gather rows
    bf16* buf = nullptr;
    size_t n = 0;
    std::vector<AgPiece> p;
    int M = 0;
    cudaStream_t s = nullptr;
  } post[2];
  bool posted[2] = {false, false};
  cudaEvent_t ev[2], fin[2];
  bf16* tmp = nullptr;
  size_t tmp_n = 0;
  Hub() {
    for (int r = 0; r < 2; r++) {
      CUDA_CHECK(cudaEventCreateWithFlags(&ev[r], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&fin[r], cudaEventDisableTiming));
    }
    tmp_n = size_t(2048) * kH;
    CUDA_CHECK(cudaMalloc(&tmp, tmp_n * 2));
  }
  ~Hub() {
    cudaFree(tmp);
    for (int r = 0; r < 2; r++) cudaEventDestroy(ev[r]), cudaEventDestroy(fin[r]);
  }
  void reset() {
    std::lock_guard<std::mutex> l(m);
    turn = 0, done[0] = done[1] = false, posted[0] = posted[1] = false;
  }
  void start(int r) {
    std::unique_lock<std::mutex> l(m);
    cv.wait(l, [&] { return turn == r; });
  }
  void finish(int r) {
    std::lock_guard<std::mutex> l(m);
    done[r] = true, turn = 1 - r;
    cv.notify_all();
  }
  void run(int r) {  // the second arriver: both posts present
    const int o = 1 - r;
    Post &a = post[r], &b = post[o];
    if (a.kind != b.kind || a.n != b.n || a.M != b.M || a.p.size() != b.p.size())
      qlog::fail("hub", "mismatched collectives (kind %d/%d, n %zu/%zu)", a.kind, b.kind, a.n, b.n);
    cudaStream_t s = a.s;
    CUDA_CHECK(cudaStreamWaitEvent(s, ev[o], 0));
    if (a.kind == 1) {
      if (a.n > tmp_n) qlog::fail("hub", "all-reduce of %zu > %zu", a.n, tmp_n);
      add_bf16(a.buf, b.buf, a.n, tmp, s);
      CUDA_CHECK(cudaMemcpyAsync(a.buf, tmp, a.n * 2, cudaMemcpyDeviceToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(b.buf, tmp, a.n * 2, cudaMemcpyDeviceToDevice, s));
    } else {
      const Post* P[2] = {r == 0 ? &a : &b, r == 0 ? &b : &a};  // by rank
      for (size_t i = 0; i < a.p.size(); i++)
        for (int d = 0; d < 2; d++)
          for (int q = 0; q < 2; q++) {
            const AgPiece &pd = P[d]->p[i], &pq = P[q]->p[i];
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(pd.dst) + pd.off + q * pd.stride, pd.dst_ld, pq.src,
                                         pq.src_ld, pq.width, a.M, cudaMemcpyDeviceToDevice, s));
          }
    }
    CUDA_CHECK(cudaEventRecord(fin[r], s));
    CUDA_CHECK(cudaStreamWaitEvent(b.s, fin[r], 0));
  }
  void coll(int r, Post p) {
    std::unique_lock<std::mutex> l(m);
    const int o = 1 - r;
    CUDA_CHECK(cudaEventRecord(ev[r], p.s));
    post[r] = std::move(p), posted[r] = true;
    if (!posted[o]) {
      if (done[o]) qlog::fail("hub", "rank %d: collective after the peer finished", r);
      turn = o;
      cv.notify_all();
      cv.wait(l, [&] { return !posted[r] && turn == r; });
      return;
    }
    run(r);
    posted[0] = posted[1] = false;
    turn = o;
    cv.notify_all();
    cv.wait(l, [&] { return turn == r; });
  }
};

class PairComm final : public PComm {
 public:
  PairComm(Hub* h, int r) : h_(h), r_(r) {}
  int rank() const override { return r_; }
  int world() const override { return 2; }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool) override {
    if (f32) qlog::fail("pair", "fp32 all-reduce not used by the drafter");
    Hub::Post p;
    p.kind = 1, p.buf = static_cast<bf16*>(buf), p.n = n, p.s = s;
    h_->coll(r_, std::move(p));
    return -1;
  }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("pair", "reduce_scatter"); }
  int gather_rows(const AgPiece* pc, int np, int M, cudaStream_t s, bool) override {
    Hub::Post p;
    p.kind = 2, p.p.assign(pc, pc + np), p.M = M, p.s = s;
    h_->coll(r_, std::move(p));
    return -1;
  }
  void join(int, cudaStream_t) override {}

 private:
  Hub* h_;
  int r_;
};

class SoloComm final : public PComm {  // timing stand-in (rank 0 of 2)
 public:
  int rank() const override { return 0; }
  int world() const override { return 1; }
  int all_reduce(void*, size_t, bool, cudaStream_t, bool) override { return -1; }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("solo", "reduce_scatter"); }
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool) override {
    for (int i = 0; i < np; i++)
      CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(p[i].dst) + p[i].off, p[i].dst_ld, p[i].src, p[i].src_ld,
                                   p[i].width, M, cudaMemcpyDeviceToDevice, s));
    return -1;
  }
  void join(int, cudaStream_t) override {}
};

// ---- one rank ---------------------------------------------------------------------------------------------------------
struct Rank {
  int r = 0;
  cudaStream_t s = nullptr;
  std::unique_ptr<Weights> W;
  bf16* embed = nullptr;
  GemmLin lm;
  std::unique_ptr<PComm> pc;
  std::unique_ptr<Caches> cache;
  std::unique_ptr<Mtp> mtp;
  std::unique_ptr<Spec> spec;
  ~Rank() {
    mtp.reset();
    spec.reset();
    cache.reset();
    gemm_free(lm);
    if (embed) cudaFree(embed);
    if (s) cudaStreamDestroy(s);
  }
};

std::unique_ptr<Hub> g_hub;
std::vector<std::unique_ptr<Rank>> g_r;
int g_nd = 5;

void setup(int nranks, const std::string& model, const std::string& table, int slots, long max_pos, int head, int nd,
           int max_rows, int feed_rows) {
  g_r.clear();
  g_hub.reset();
  g_nd = nd;
  if (nranks == 2) g_hub = std::make_unique<Hub>();
  for (int r = 0; r < nranks; r++) {
    auto R = std::make_unique<Rank>();
    R->r = r;
    CUDA_CHECK(cudaStreamCreateWithFlags(&R->s, cudaStreamNonBlocking));
    R->W = std::make_unique<Weights>(model, table, r);
    std::vector<int64_t> sh;
    auto e = R->W->slice("model.language_model.embed_tokens.weight", &sh);
    if (sh.size() != 2 || sh[0] != kVH || sh[1] != kH) qlog::fail("mtp-test", "embed slice");
    CUDA_CHECK(cudaMalloc(&R->embed, e.size()));
    CUDA_CHECK(cudaMemcpy(R->embed, e.data(), e.size(), cudaMemcpyHostToDevice));
    R->lm = gemm_upload(*R->W, {"lm_head.weight"});
    if (nranks == 2) R->pc = std::make_unique<PairComm>(g_hub.get(), r);
    else R->pc = std::make_unique<SoloComm>();
    MtpCfg c;
    c.rank = r, c.tp = 2, c.slots = slots, c.max_pos = max_pos, c.ndraft = nd, c.head = head;
    c.max_rows = max_rows, c.feed_rows = feed_rows, c.graphs = nranks == 1, c.t_all = true;
    MtpShared m;
    m.embed = R->embed, m.vocab_off = r * kVH, m.vocab_rows = kVH, m.vocab = kV, m.lm_head = &R->lm;
    m.comm = R->pc.get(), m.s = R->s;
    R->mtp = std::make_unique<Mtp>(c, m);
    R->cache = std::make_unique<Caches>(slots, max_pos, 256, nullptr, r);
    R->mtp->declare(*R->cache);
    R->cache->ready(R->s);
    R->mtp->bind(*R->cache);
    R->mtp->upload(*R->W);
    R->mtp->t_eager(nranks == 2);
    R->spec = std::make_unique<Spec>(slots, 128, nd, kV, R->s);
    qlog::info("mtp-test", "rank %d ready: drafter %.2f GiB weights, %.0f MiB work", r,
               double(R->mtp->weight_bytes()) / (1 << 30), double(R->mtp->work_bytes()) / (1 << 20));
    g_r.push_back(std::move(R));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

void close_all() {
  CUDA_CHECK(cudaDeviceSynchronize());
  g_r.clear();
  g_hub.reset();
}

torch::Tensor dev_copy(const void* p, size_t bytes, std::vector<int64_t> shape, torch::Dtype dt, cudaStream_t s) {
  auto t = torch::empty(shape, torch::TensorOptions().dtype(dt).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(t.data_ptr(), p, bytes, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return t;
}

// The reference's chain: rows 0 … n − 1 (hidden h [n][4096] bf16 cuda), next[i] the token after row i (the last −1:
// held), then one draft at q.pos = n with q.last = last. Both ranks; returns rank 0's per-step tensors + every rank's
// drafts.
py::dict ref_run(torch::Tensor h, std::vector<int> next, int last, float temp, int head, bool kv8, bool ehs, int nd,
                 uint64_t seed) {
  const int n = int(h.size(0));
  if (int(next.size()) != n || h.scalar_type() != torch::kBFloat16 || !h.is_cuda() || !h.is_contiguous())
    qlog::fail("mtp-test", "ref_run: h [n][4096] bf16 cuda, n next tokens");
  const bf16* hp = reinterpret_cast<const bf16*>(h.data_ptr());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<std::vector<int>> drafts(g_r.size());
  std::vector<double> ms(g_r.size());
  auto work = [&](int r) {
    Rank& R = *g_r[r];
    if (g_hub) g_hub->start(r);
    R.mtp->t_head(head);
    R.mtp->t_kvb(kv8);
    R.mtp->t_eh(ehs);
    R.mtp->t_nd(nd);
    R.mtp->reset(0);
    R.mtp->feed(hp, kH, {MtpRows{0, 0, n, 0, next}}, true);
    SpecSeq q;
    q.slot = 0, q.pos = n, q.last = last, q.temp = temp, q.seed = seed;
    R.mtp->draft({&q}, hp, kH, {MtpRows{0, 0, 0, 0, {}}}, *R.spec);
    drafts[r] = q.drafts;
    ms[r] = R.mtp->t_last_ms();
    if (g_hub) g_hub->finish(r);
  };
  if (g_r.size() == 2) {
    g_hub->reset();
    std::thread t0(work, 0), t1(work, 1);
    t0.join(), t1.join();
  } else {
    work(0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  Rank& R = *g_r[0];
  py::dict d;
  py::list dl;
  for (auto& v : drafts) dl.append(v);
  d["drafts"] = dl;
  d["ms"] = ms;
  std::vector<torch::Tensor> lg, g, u;
  for (int k = 0; k < g_nd; k++) {
    lg.push_back(dev_copy(R.mtp->t_logits(k), size_t(kV) * 4, {kV}, torch::kFloat32, R.s));
    g.push_back(dev_copy(R.mtp->t_g(k), size_t(kH) * 2, {kH}, torch::kBFloat16, R.s));
    u.push_back(dev_copy(R.mtp->t_u(k), size_t(kH) * 2, {kH}, torch::kBFloat16, R.s));
  }
  d["logits"] = torch::stack(lg), d["g"] = torch::stack(g), d["u"] = torch::stack(u);
  int ld = 0;
  const int* cnt = nullptr;
  const int* lst = R.mtp->t_list(&ld, &cnt);
  d["list"] = dev_copy(lst, size_t(ld) * 4, {ld}, torch::kInt32, R.s);
  d["cnt"] = dev_copy(cnt, 4, {1}, torch::kInt32, R.s);
  d["attn"] = dev_copy(R.mtp->t_buf(0), size_t(kH) * 2, {kH}, torch::kBFloat16, R.s);
  d["r"] = dev_copy(R.mtp->t_buf(1), size_t(kH) * 2, {kH}, torch::kBFloat16, R.s);
  d["moe"] = dev_copy(R.mtp->t_buf(2), size_t(kH) * 2, {kH}, torch::kBFloat16, R.s);
  d["ids"] = dev_copy(R.mtp->t_ids(), 32, {8}, torch::kInt32, R.s);
  if (g_r.size() == 2) {  // rank 1's logits row too (must equal rank 0's after the gather)
    Rank& Q = *g_r[1];
    std::vector<torch::Tensor> l1;
    for (int k = 0; k < g_nd; k++) l1.push_back(dev_copy(Q.mtp->t_logits(k), size_t(kV) * 4, {kV}, torch::kFloat32, Q.s));
    d["logits_r1"] = torch::stack(l1);
  }
  return d;
}

// Timing (solo, rank 0): B sequences with ctx tokens of synthetic context each (fed in prefill passes from random
// hidden rows), then `reps` draft rounds of `rows` step-0 rows a sequence (positions advancing), drafts graphed.
// Returns the per-round ms (draft() wall: inputs up, graph, drafts down).
// prof: the rounds in core/stage.h sync mode 2 (every MTP_CHK stage synchronized, eager): "prof" = [(stage, ms a
// round)] (the first round excluded).
py::dict time_run(int B, int rows, int ctx, int reps, float temp, int head, bool kv8, bool ehs, bool prof) {
  Rank& R = *g_r[0];
  R.mtp->t_head(head);
  R.mtp->t_kvb(kv8);
  R.mtp->t_eh(ehs);
  R.mtp->t_nd(g_nd);
  const int nh = std::max(ctx, rows * B);
  auto hb = torch::randn({nh, kH}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
  const bf16* hp = reinterpret_cast<const bf16*>(hb.data_ptr());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<SpecSeq> q(B);
  for (int b = 0; b < B; b++) {
    R.mtp->reset(b);
    std::vector<int> nx(ctx);
    for (int i = 0; i < ctx; i++) nx[i] = (i * 7919 + b * 104729) % kV;
    R.mtp->feed(hp, kH, {MtpRows{b, 0, ctx, 0, nx}}, true);
    q[b].slot = b, q[b].pos = ctx, q[b].last = 1000 + b, q[b].temp = temp, q[b].seed = 1234 + b;
  }
  std::vector<double> ms;
  if (prof) set_sync_mode(2);
  for (int it = 0; it < reps; it++) {
    if (prof && it == 1) prof_take();
    if (prof) chk_begin(R.s);
    std::vector<SpecSeq*> qs;
    std::vector<MtpRows> rs;
    for (int b = 0; b < B; b++) {
      qs.push_back(&q[b]);
      std::vector<int> nx(rows - 1);
      for (int i = 0; i < rows - 1; i++) nx[i] = 2000 + i + b;
      rs.push_back(MtpRows{b, q[b].pos - rows, rows, b * rows, nx});
    }
    R.mtp->draft(qs, hp, kH, rs, *R.spec);
    ms.push_back(R.mtp->t_last_ms());
    for (int b = 0; b < B; b++) q[b].pos += rows, q[b].last = q[b].drafts.empty() ? 7 : q[b].drafts[0];
  }
  py::dict d;
  d["ms"] = ms;
  if (prof) {
    py::list pl;
    for (auto& l : prof_take()) pl.append(py::make_tuple(l.what, l.line, l.ms / std::max(1, reps - 1)));
    set_sync_mode(0);
    d["prof"] = pl;
  }
  return d;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("setup", &setup, "nranks (2: pair on one GPU, 1: solo rank 0), model dir, table tsv, slots, max_pos, head, "
        "ndraft, max_rows, feed_rows");
  m.def("close", &close_all);
  m.def("ref_run", &ref_run);
  m.def("time_run", &time_run);
}
