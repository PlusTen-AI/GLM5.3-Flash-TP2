// dflash.cc — the DFlash2 drafter (contract and math: dflash.h; kernels: kernels/dflash).
// One draft() call, eager on the engine's stream: the kept rows' context (aux gather → fc (own columns) → row
// all-gather → hidden_norm → K / V of the 5 layers (own heads) → k norm + RoPE → rings), the block (embed → AR → 5
// layers: norm, conv, q‖k‖v, norms + RoPE, ring store, attention, o → AR, conv, norm, conv, gate‖up, SwiGLU, down → AR,
// conv → final norm), the mask rows' head (top 16 a vocab half → gather → merge), hidden_projection, edges, then the walk
// (N × (walk row, sample_rows)), the q rows into spec.qs, the drafts to the host. With DflOpt (dflash.h "Drafts a
// round"): the walk's probabilities read back, the stopping rule on the host.
#include "model/dflash.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#include "core/log.h"
#include "core/stage.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dhead/dhead.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"

namespace glm53f {

namespace {

constexpr int kH = dfl::kH;
constexpr int kQ = dfl::kQh * dfl::kHd;      // q a rank (2048)
constexpr int kKv = dfl::kKvh * dfl::kHd;    // k (or v) a rank (512)
constexpr int kQkv = kQ + 2 * kKv;           // 3072
constexpr int kI = 6144;                     // intermediate a rank (12288 / 2)
constexpr int kFcIn = kDflAux * kH;          // 20480
constexpr int kFcOut = kH / 2;               // fc columns a rank
constexpr int kCtxKv = dfl::kLayers * 2 * kKv;  // 5120: the context K / V of every layer (own heads)
#define DFL_CHK(s, what) chk_stage(s, what, 7168 + __LINE__)

template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
uint16_t f2bf(float f) {  // round to nearest even (finite inputs)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
std::vector<uint16_t> mx_to_bf16(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, long n, int k) {
  std::vector<uint16_t> o(size_t(n) * k);
  const int nt = std::max(1, std::min<int>(16, int(std::thread::hardware_concurrency())));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (long r = t; r < n; r += nt)
        for (int j = 0; j < k; j++)
          o[size_t(r) * k + j] =
              f2bf(e4m3_to_float(w[size_t(r) * k + j]) * ue8m0_to_float(s[size_t(r) * (k / 32) + j / 32]));
    });
  for (auto& x : th) x.join();
  return o;
}

// ---- the checkpoint: one safetensors file, every tensor BF16 ------------------------------------------------------
struct St {
  int fd = -1;
  uint64_t base = 0;
  std::string hdr, path;
  struct Ent {
    std::vector<int64_t> shape;
    uint64_t off = 0, len = 0;
  };
  explicit St(const std::string& p) : path(p) {
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) qlog::fail("dflash", "cannot open %s", p.c_str());
    uint64_t n = 0;
    if (::pread(fd, &n, 8, 0) != 8 || n > (64u << 20)) qlog::fail("dflash", "%s: header", p.c_str());
    hdr.resize(n);
    if (::pread(fd, hdr.data(), n, 8) != ssize_t(n)) qlog::fail("dflash", "%s: header", p.c_str());
    base = 8 + n;
  }
  ~St() {
    if (fd >= 0) ::close(fd);
  }
  Ent get(const std::string& name) const {
    const size_t k = hdr.find("\"" + name + "\"");
    if (k == std::string::npos) qlog::fail("dflash", "checkpoint: no %s", name.c_str());
    const size_t e = hdr.find('}', k);
    const std::string o = hdr.substr(k, e - k);
    if (o.find("\"BF16\"") == std::string::npos) qlog::fail("dflash", "%s: not BF16", name.c_str());
    Ent t;
    size_t a = o.find("\"shape\"");
    a = o.find('[', a);
    const size_t b = o.find(']', a);
    std::stringstream ss(o.substr(a + 1, b - a - 1));
    std::string x;
    while (std::getline(ss, x, ','))
      if (x.find_first_not_of(' ') != std::string::npos) t.shape.push_back(std::stoll(x));
    a = o.find('[', o.find("\"data_offsets\""));
    unsigned long long b0 = 0, b1 = 0;
    if (std::sscanf(o.c_str() + a, "[%llu , %llu]", &b0, &b1) != 2 && std::sscanf(o.c_str() + a, "[%llu,%llu]", &b0, &b1) != 2)
      qlog::fail("dflash", "%s: offsets", name.c_str());
    t.off = base + b0, t.len = b1 - b0;
    return t;
  }
  // the whole tensor (bf16 elements); shape checked against `want`
  std::vector<uint16_t> read(const std::string& name, std::vector<int64_t> want) const {
    const Ent t = get(name);
    if (t.shape != want) qlog::fail("dflash", "%s: shape not as expected", name.c_str());
    std::vector<uint16_t> v(t.len / 2);
    size_t done = 0;
    while (done < t.len) {
      const ssize_t r = ::pread(fd, reinterpret_cast<uint8_t*>(v.data()) + done, t.len - done, off_t(t.off + done));
      if (r <= 0) qlog::fail("dflash", "%s: read", name.c_str());
      done += size_t(r);
    }
    return v;
  }
};
// rows [r0, r0 + n) of a row-major [*, k] matrix · columns [c0, c0 + n) of [rows, k]
std::vector<uint16_t> rows_of(const std::vector<uint16_t>& m, int k, long r0, long n) {
  return std::vector<uint16_t>(m.begin() + r0 * k, m.begin() + (r0 + n) * k);
}
std::vector<uint16_t> cols_of(const std::vector<uint16_t>& m, long rows, int k, int c0, int n) {
  std::vector<uint16_t> o(size_t(rows) * n);
  for (long r = 0; r < rows; r++) std::memcpy(&o[size_t(r) * n], &m[size_t(r) * k + c0], size_t(n) * 2);
  return o;
}
template <typename T>
T* up(const std::vector<T>& v) {
  T* d = dmalloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

struct DLayer {
  bf16 *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kn = nullptr, *base_a = nullptr, *base_m = nullptr;
  Lin kp_a, kp_m, qkv, o, gu, down;
  Lin q4[6];  // P3300: NVFP4 copies of kp_a, kp_m, qkv, o, gu, down
};

// device inputs of a call (one block, int32 / float / u64 arrays at fixed offsets)
enum { I_IDS, I_POS, I_SLOTR, I_P0, I_SLOTB, I_ANCH, I_SROWS, I_TEMP, I_TOPK, I_TOPP, I_MINP, I_SEED, I_CTR, I_N };

}  // namespace

struct Dflash::Impl {
  DflCfg c;
  DflShared sh;
  int S = 0, N = 7, VH = 0, V = 0;
  DLayer L[dfl::kLayers];
  Lin fc, kvc, hpj, lmq;
  bf16 *hn_w = nullptr, *norm_w = nullptr, *kn_all = nullptr, *pred = nullptr, *succ = nullptr;
  bool head_nv = true, w4on = false;
  int k_ring = -1;
  uint8_t* rb[dfl::kLayers] = {};
  long long rstride = 0;
  // block buffers (MB = S · 16 rows), context buffers (F = feed_rows), candidates (NR = S · 15)
  int MBm = 0, NRm = 0, F = 0;
  bf16 *E = nullptr, *H = nullptr, *RS[3] = {}, *X = nullptr, *CF = nullptr, *HC = nullptr, *QKV = nullptr, *O = nullptr,
       *A = nullptr, *GU = nullptr, *ACT = nullptr, *OUT = nullptr, *OH = nullptr, *HP = nullptr;
  float *LH = nullptr, *UN = nullptr, *SC = nullptr, *Q = nullptr, *PROB = nullptr, *AWS = nullptr;
  void *REC = nullptr, *C16 = nullptr, *C2 = nullptr;
  int *IDS = nullptr, *TOK = nullptr, *OLD = nullptr;
  bf16 *XA = nullptr, *CH = nullptr, *C = nullptr, *CN = nullptr, *KV = nullptr;
  int *CROWS = nullptr, *CPOS = nullptr, *CSLOT = nullptr;
  // the call's inputs
  size_t ioff[I_N + 1] = {};
  uint8_t *hin = nullptr, *din = nullptr;
  int* htok = nullptr;
  float* hprb = nullptr;  // the walk's probabilities on the host (P3303's rule)
  GemmWs ws;
  std::vector<uint32_t> nonce;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  float last_ms = 0.f;
  size_t wbytes = 0, workb = 0;
  int last_B = 0;

  cudaStream_t st() const { return sh.s; }
  template <typename T>
  T* at(int i) const { return reinterpret_cast<T*>(din + ioff[i]); }
  template <typename T>
  T* hat(int i) const { return reinterpret_cast<T*>(hin + ioff[i]); }
  void ar(bf16* b, size_t n) { sh.comm->all_reduce(b, n, false, st(), false); }
  const Lin& pick(const DLayer& l, int i, int M) const {
    const Lin* bf[6] = {&l.kp_a, &l.kp_m, &l.qkv, &l.o, &l.gu, &l.down};
    return w4on && l.q4[i].w && M <= kDecodeRows ? l.q4[i] : *bf[i];
  }
  void ctx(const bf16* aux, const std::vector<DflRows>& rows);
  void block(int B, int R);
  void cands(int B, int N);
};

Dflash::Dflash(const DflCfg& c, const DflShared& sh) : p_(std::make_unique<Impl>()) {
  auto& P = *p_;
  P.c = c, P.sh = sh;
  P.S = c.slots, P.VH = sh.vocab_rows, P.V = sh.vocab;
  if (c.tp != 2) qlog::fail("dflash", "TP %d (TP2 only)", c.tp);
  if (c.ndraft < 1 || c.ndraft > kDflMaxDraft) qlog::fail("dflash", "%d drafts (1 … %d)", c.ndraft, kDflMaxDraft);
  P.N = c.ndraft;
  P.head_nv = c.head_nvfp4, P.w4on = c.w4;
  P.nonce.assign(P.S, 0);
  const int S = P.S;
  P.MBm = S * dfl::kMaxRows, P.NRm = S * kDflMaxDraft, P.F = std::max(c.feed_rows, P.MBm);
  const size_t MB = P.MBm, NR = P.NRm, F = P.F;
  P.E = dmalloc<bf16>(MB * kH), P.H = dmalloc<bf16>(MB * kH), P.X = dmalloc<bf16>(MB * kH);
  for (auto& r : P.RS) r = dmalloc<bf16>(MB * kH);
  P.CF = dmalloc<bf16>(MB * 1024), P.HC = dmalloc<bf16>(MB * kH), P.QKV = dmalloc<bf16>(MB * kQkv);
  P.O = dmalloc<bf16>(MB * kQ), P.A = dmalloc<bf16>(MB * kH), P.GU = dmalloc<bf16>(MB * 2 * kI);
  P.ACT = dmalloc<bf16>(MB * kI), P.OUT = dmalloc<bf16>(MB * kH), P.OH = dmalloc<bf16>(NR * kH);
  P.HP = dmalloc<bf16>(NR * dfl::kRank), P.LH = dmalloc<float>(NR * P.VH);
  P.REC = dmalloc<uint8_t>(NR * kSparseRec * 8), P.C16 = dmalloc<uint8_t>(NR * dfl::kTopK * 8);
  P.C2 = dmalloc<uint8_t>(NR * 2 * dfl::kTopK * 8);
  P.IDS = dmalloc<int>(NR * dfl::kTopK), P.UN = dmalloc<float>(NR * dfl::kTopK);
  P.SC = dmalloc<float>(NR * dfl::kTopK * dfl::kTopK);
  P.Q = dmalloc<float>(size_t(kDflMaxDraft) * S * P.V), P.PROB = dmalloc<float>(NR);
  dfl::fill_ninf(P.Q, size_t(kDflMaxDraft) * S * P.V, sh.s);
  P.OLD = dmalloc<int>(size_t(kDflMaxDraft) * S * dfl::kTopK);
  CUDA_CHECK(cudaMemset(P.OLD, 0xff, size_t(kDflMaxDraft) * S * dfl::kTopK * 4));  // −1: none
  P.TOK = dmalloc<int>(NR);
  P.AWS = dmalloc<float>(dfl::block_attn_ws_bytes(S, dfl::kMaxRows) / 4);
  P.XA = dmalloc<bf16>(F * kFcIn), P.CH = dmalloc<bf16>(F * kFcOut), P.C = dmalloc<bf16>(F * kH);
  P.CN = dmalloc<bf16>(F * kH), P.KV = dmalloc<bf16>(F * kCtxKv);
  P.CROWS = dmalloc<int>(F), P.CPOS = dmalloc<int>(F), P.CSLOT = dmalloc<int>(F);
  {  // the call's input block
    const size_t n[I_N] = {MB * 4, MB * 4, MB * 4, size_t(S) * 4, size_t(S) * 4, size_t(S) * 4, NR * 4, size_t(S) * 4,
                           size_t(S) * 4, size_t(S) * 4, size_t(S) * 4, size_t(S) * 8, NR * 8};
    size_t o = 0;
    for (int i = 0; i < I_N; i++) P.ioff[i] = o, o += (n[i] + 15) / 16 * 16;
    P.ioff[I_N] = o;
    CUDA_CHECK(cudaMallocHost(&P.hin, o));
    P.din = dmalloc<uint8_t>(o);
    CUDA_CHECK(cudaMallocHost(&P.htok, NR * 4));
    CUDA_CHECK(cudaMallocHost(&P.hprb, NR * 4));
  }
  P.ws = gemm_ws_alloc(std::max<int>(int(NR), 64), kH, 6144);
  CUDA_CHECK(cudaEventCreate(&P.ev0));
  CUDA_CHECK(cudaEventCreate(&P.ev1));
  P.workb = (MB * kH * 2) * 9 + MB * (1024 + kQkv + kQ + 3 * kI) * 2 + NR * kH * 2 + NR * P.VH * 4 +
            size_t(kDflMaxDraft) * S * P.V * 4 + dfl::block_attn_ws_bytes(S, dfl::kMaxRows) +
            F * (kFcIn + kFcOut + 2 * kH + kCtxKv) * 2;
  CUDA_CHECK(cudaStreamSynchronize(sh.s));
}

Dflash::~Dflash() {
  auto& P = *p_;
  cudaDeviceSynchronize();
  for (auto& l : P.L) {
    for (Lin* x : {&l.kp_a, &l.kp_m, &l.qkv, &l.o, &l.gu, &l.down}) lin_free(*x);
    for (auto& x : l.q4) lin_free(x);
    for (void* p : {(void*)l.in_ln, (void*)l.post_ln, (void*)l.qn, (void*)l.kn, (void*)l.base_a, (void*)l.base_m})
      if (p) cudaFree(p);
  }
  for (Lin* x : {&P.fc, &P.kvc, &P.hpj, &P.lmq}) lin_free(*x);
  for (void* p : {(void*)P.hn_w, (void*)P.norm_w, (void*)P.kn_all, (void*)P.pred, (void*)P.succ, (void*)P.E, (void*)P.H,
                  (void*)P.X, (void*)P.RS[0], (void*)P.RS[1], (void*)P.RS[2], (void*)P.CF, (void*)P.HC, (void*)P.QKV,
                  (void*)P.O, (void*)P.A, (void*)P.GU, (void*)P.ACT, (void*)P.OUT, (void*)P.OH, (void*)P.HP,
                  (void*)P.LH, (void*)P.UN, (void*)P.SC, (void*)P.Q, (void*)P.PROB, (void*)P.AWS, P.REC, P.C16, P.C2,
                  (void*)P.IDS, (void*)P.TOK, (void*)P.OLD, (void*)P.XA, (void*)P.CH, (void*)P.C, (void*)P.CN,
                  (void*)P.KV, (void*)P.CROWS, (void*)P.CPOS, (void*)P.CSLOT, (void*)P.din})
    if (p) cudaFree(p);
  if (P.hin) cudaFreeHost(P.hin);
  if (P.htok) cudaFreeHost(P.htok);
  if (P.hprb) cudaFreeHost(P.hprb);
  gemm_ws_free(P.ws);
  if (P.ev0) cudaEventDestroy(P.ev0);
  if (P.ev1) cudaEventDestroy(P.ev1);
}

void Dflash::declare(Caches& c) {
  auto& P = *p_;
  P.k_ring = c.state_kind("dfl.ring", size_t(dfl::kRing) * dfl::kPosBytes, dfl::kLayers);
}

void Dflash::bind(const Caches& c) {
  auto& P = *p_;
  if (P.k_ring < 0) qlog::fail("dflash", "bind before declare");
  for (int l = 0; l < dfl::kLayers; l++) {
    const StateView v = c.state(P.k_ring, l);
    if (v.pages != 1) qlog::fail("dflash", "ring pages %d", v.pages);
    P.rb[l] = v.base;
    if (l && v.stride != P.rstride) qlog::fail("dflash", "ring strides differ");
    P.rstride = v.stride;
  }
}

void Dflash::upload() {
  auto& P = *p_;
  {  // the config this code was written for
    std::ifstream f(P.c.dir + "/config.json");
    std::stringstream b;
    b << f.rdbuf();
    const std::string j = b.str();
    for (const char* k : {"\"DFlash2DraftModel\"", "\"block_size\": 8", "\"mask_token_id\": 154856",
                          "\"selector_top_k\": 16", "\"selector_rank\": 256", "\"conv_kernel_size\": 2",
                          "\"conv_group_size\": 16", "\"sliding_window\": 2048", "\"is_causal\": false",
                          "\"num_hidden_layers\": 5", "\"rope_theta\": 10000.0"})
      if (j.find(k) == std::string::npos) qlog::fail("dflash", "%s/config.json: no %s", P.c.dir.c_str(), k);
  }
  St st(P.c.dir + "/model.safetensors");
  const int r = P.c.rank;
  const int pack = patch::on(patch::lin_pack12) ? (patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both)
                                                : kPack12None;
  const double pb = pack == kPack12Only ? 1.5 : pack == kPack12Both ? 3.5 : 2.0;
  size_t b = 0;
  auto lin = [&](const std::vector<uint16_t>& w, int n, int k, Lin* q4) {
    b += size_t(pb * n * k);
    if (q4 && P.c.w4) {
      *q4 = lin_make_nvfp4(n, k, reinterpret_cast<const bf16*>(w.data()));
      b += size_t(n) * k / 2 + size_t(n) * k / 16;
    }
    return lin_make(WMat::BF16, n, k, reinterpret_cast<const uint8_t*>(w.data()), nullptr, 0, pack);
  };
  auto vec = [&](const std::string& n, std::vector<int64_t> sh) {
    auto v = st.read(n, sh);
    b += v.size() * 2;
    return reinterpret_cast<bf16*>(up(v));
  };
  {  // fc: output columns of this rank
    const auto w = st.read("fc.weight", {kH, kFcIn});
    P.fc = lin(rows_of(w, kFcIn, long(r) * kFcOut, kFcOut), kFcOut, kFcIn, nullptr);
  }
  P.hn_w = vec("hidden_norm.weight", {kH});
  P.norm_w = vec("norm.weight", {kH});
  std::vector<uint16_t> kvc, kn_all;
  for (int l = 0; l < dfl::kLayers; l++) {
    DLayer& d = P.L[l];
    const std::string p = "layers." + std::to_string(l) + ".";
    d.in_ln = vec(p + "input_layernorm.weight", {kH});
    d.post_ln = vec(p + "post_attention_layernorm.weight", {kH});
    d.qn = vec(p + "self_attn.q_norm.weight", {dfl::kHd});
    const auto kn = st.read(p + "self_attn.k_norm.weight", {dfl::kHd});
    d.kn = reinterpret_cast<bf16*>(up(kn));
    kn_all.insert(kn_all.end(), kn.begin(), kn.end());
    d.base_a = vec(p + "attention_conv.base_kernel", {2, 2, kH});
    d.base_m = vec(p + "mlp_conv.base_kernel", {2, 2, kH});
    d.kp_a = lin(st.read(p + "attention_conv.kernel_projection.weight", {1024, kH}), 1024, kH, &d.q4[0]);
    d.kp_m = lin(st.read(p + "mlp_conv.kernel_projection.weight", {1024, kH}), 1024, kH, &d.q4[1]);
    {  // q ‖ k ‖ v of this rank's heads; the context K / V rows
      const auto q = st.read(p + "self_attn.q_proj.weight", {4096, kH});
      const auto k = st.read(p + "self_attn.k_proj.weight", {1024, kH});
      const auto v = st.read(p + "self_attn.v_proj.weight", {1024, kH});
      auto w = rows_of(q, kH, long(r) * kQ, kQ);
      const auto ko = rows_of(k, kH, long(r) * kKv, kKv), vo = rows_of(v, kH, long(r) * kKv, kKv);
      w.insert(w.end(), ko.begin(), ko.end());
      w.insert(w.end(), vo.begin(), vo.end());
      d.qkv = lin(w, kQkv, kH, &d.q4[2]);
      kvc.insert(kvc.end(), ko.begin(), ko.end());
      kvc.insert(kvc.end(), vo.begin(), vo.end());
    }
    d.o = lin(cols_of(st.read(p + "self_attn.o_proj.weight", {kH, 4096}), kH, 4096, r * kQ, kQ), kH, kQ, &d.q4[3]);
    {
      const auto g = st.read(p + "mlp.gate_proj.weight", {2 * kI, kH});
      const auto u = st.read(p + "mlp.up_proj.weight", {2 * kI, kH});
      auto w = rows_of(g, kH, long(r) * kI, kI);
      const auto uo = rows_of(u, kH, long(r) * kI, kI);
      w.insert(w.end(), uo.begin(), uo.end());
      d.gu = lin(w, 2 * kI, kH, &d.q4[4]);
    }
    d.down = lin(cols_of(st.read(p + "mlp.down_proj.weight", {kH, 2 * kI}), kH, 2 * kI, r * kI, kI), kH, kI, &d.q4[5]);
  }
  P.kvc = lin(kvc, kCtxKv, kH, nullptr);
  P.kn_all = reinterpret_cast<bf16*>(up(kn_all));
  P.hpj = lin(st.read("candidate_selector.hidden_projection.weight", {dfl::kRank, kH}), dfl::kRank, kH, nullptr);
  P.pred = vec("candidate_selector.predecessor_codebook", {P.V, dfl::kRank});
  P.succ = vec("candidate_selector.successor_codebook", {P.V, dfl::kRank});
  // the draft head copy (P801's form): this rank's lm_head half, exact bf16 (MXFP8 dequant), then NVFP4
  if (P.c.head_nvfp4 && P.sh.W) {
    std::vector<int64_t> s1, s2;
    auto w = P.sh.W->slice("lm_head.weight", &s1);
    auto s = P.sh.W->slice("lm_head.weight_scale", &s2);
    if (s1.size() != 2 || s1[0] != P.VH || s1[1] != kH) qlog::fail("dflash", "lm_head slice");
    const auto hb = mx_to_bf16(w, s, P.VH, kH);
    P.lmq = lin_make_nvfp4(P.VH, kH, reinterpret_cast<const bf16*>(hb.data()));
    b += size_t(P.VH) * kH / 2 + size_t(P.VH) * kH / 16;
  }
  P.head_nv = P.c.head_nvfp4 && P.lmq.w;
  CUDA_CHECK(cudaDeviceSynchronize());
  P.wbytes = b;
  qlog::info("dflash", "rank %d · %s · %.2f GiB weights (%s%s) · %d drafts a round", r, P.c.dir.c_str(),
             double(b) / (1 << 30), pack == kPack12Only ? "12-bit" : pack == kPack12Both ? "bf16 + 12-bit" : "bf16",
             P.c.w4 ? " + NVFP4 layer copies" : "", P.N);
}

size_t Dflash::weight_bytes() const { return p_->wbytes; }
size_t Dflash::work_bytes() const { return p_->workb; }
int Dflash::ndraft() const { return p_->N; }
void Dflash::set_ndraft(int n) {
  if (n < 1 || n > kDflMaxDraft) qlog::fail("dflash", "set_ndraft %d", n);
  p_->N = n;
}
void Dflash::reset(int slot) {
  if (slot < 0 || slot >= p_->S) qlog::fail("dflash", "reset: slot %d", slot);
  p_->nonce[slot] = 0;
}

// ---- context ----------------------------------------------------------------------------------------------------------
void Dflash::Impl::ctx(const bf16* aux, const std::vector<DflRows>& rows) {
  cudaStream_t s = st();
  std::vector<int> cr, cp, cs;
  for (const DflRows& x : rows) {
    if (x.n <= 0) continue;
    const int skip = std::max(0, x.n - (dfl::kWin - 1));  // no later block reads further back
    for (int i = skip; i < x.n; i++) cr.push_back(x.row + i), cp.push_back(x.pos0 + i), cs.push_back(x.slot);
  }
  for (size_t o = 0; o < cr.size(); o += size_t(F)) {
    const int M = int(std::min(cr.size() - o, size_t(F)));
    CUDA_CHECK(cudaMemcpyAsync(CROWS, cr.data() + o, M * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(CPOS, cp.data() + o, M * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(CSLOT, cs.data() + o, M * 4, cudaMemcpyHostToDevice, s));
    gather_rows(aux, long(kFcIn) * 2, CROWS, M, XA, long(kFcIn) * 2, kFcIn * 2, s);
    lin_forward(fc, XA, CH, M, s);
    DFL_CHK(s, "dfl.fc");
    const AgPiece pc{CH, C, (long long)kFcOut * 2, (long long)kH * 2, 0, (long long)kFcOut * 2, kFcOut * 2};
    sh.comm->gather_rows(&pc, 1, M, s, false);
    DFL_CHK(s, "dfl.fc_ag");
    dhead::rmsnorm(C, kH, nullptr, hn_w, kH, M, CN, kH, s);
    lin_forward(kvc, CN, KV, M, s);
    DFL_CHK(s, "dfl.ctx_kv");
    dfl::qk_norm_rope(KV, kCtxKv, M, dfl::kLayers, 2 * kKv, 0, dfl::kKvh, kn_all, CPOS, s);
    for (int l = 0; l < dfl::kLayers; l++)
      dfl::ring_store(KV + size_t(l) * 2 * kKv, KV + size_t(l) * 2 * kKv + kKv, kCtxKv, M, CSLOT, CPOS, rb[l], rstride, s);
    DFL_CHK(s, "dfl.ctx_store");
  }
}

void Dflash::feed(const bf16* aux, const std::vector<DflRows>& rows) { p_->ctx(aux, rows); }

// ---- the block --------------------------------------------------------------------------------------------------------
void Dflash::Impl::block(int B, int R) {
  cudaStream_t s = st();
  const int MB = B * R;
  embed_half(sh.embed, sh.vocab_off, sh.vocab_rows, kH, at<int>(I_IDS), MB, E, s);
  ar(E, size_t(MB) * kH);
  DFL_CHK(s, "dfl.embed");
  const bf16* res = E;
  int ri = 0;
  auto next_res = [&]() { bf16* p = RS[ri]; ri = (ri + 1) % 3; return p; };
  const int* pos = at<int>(I_POS);
  for (int l = 0; l < dfl::kLayers; l++) {
    const DLayer& d = L[l];
    if (l == 0) {
      dhead::rmsnorm(E, kH, nullptr, d.in_ln, kH, MB, X, kH, s);
    } else {
      bf16* rr = next_res();
      dhead::add_rmsnorm(H, res, nullptr, d.in_ln, MB, rr, X, s);
      res = rr;
    }
    lin_forward(pick(d, 0, MB), X, CF, MB, s);
    dfl::conv2(X, CF, 0, d.base_a, MB, R, HC, s);
    lin_forward(pick(d, 2, MB), HC, QKV, MB, s);
    DFL_CHK(s, "dfl.qkv");
    dfl::qk_norm_rope(QKV, kQkv, MB, 1, 0, 0, dfl::kQh, d.qn, pos, s);
    dfl::qk_norm_rope(QKV, kQkv, MB, 1, 0, dfl::kQh, dfl::kKvh, d.kn, pos, s);
    dfl::ring_store(QKV + kQ, QKV + kQ + kKv, kQkv, MB, at<int>(I_SLOTR), pos, rb[l], rstride, s);
    dfl::block_attn(QKV, kQkv, at<int>(I_P0), at<int>(I_SLOTB), B, R, rb[l], rstride, AWS, O, s);
    DFL_CHK(s, "dfl.attn");
    lin_forward(pick(d, 3, MB), O, A, MB, s);
    ar(A, size_t(MB) * kH);
    DFL_CHK(s, "dfl.o");
    dfl::conv2(A, CF, 1, d.base_a + 2 * kH, MB, R, H, s);
    {
      bf16* rr = next_res();
      dhead::add_rmsnorm(H, res, nullptr, d.post_ln, MB, rr, X, s);
      res = rr;
    }
    lin_forward(pick(d, 1, MB), X, CF, MB, s);
    dfl::conv2(X, CF, 0, d.base_m, MB, R, HC, s);
    lin_forward(pick(d, 4, MB), HC, GU, MB, s);
    dfl::silu_rows(GU, MB, kI, ACT, s);
    lin_forward(pick(d, 5, MB), ACT, A, MB, s);
    ar(A, size_t(MB) * kH);
    DFL_CHK(s, "dfl.mlp");
    dfl::conv2(A, CF, 1, d.base_m + 2 * kH, MB, R, H, s);
  }
  dhead::add_rmsnorm(H, res, nullptr, norm_w, MB, next_res(), OUT, s);
  DFL_CHK(s, "dfl.norm");
}

// the mask rows' head, candidates and selector scores
void Dflash::Impl::cands(int B, int N) {
  cudaStream_t s = st();
  const int NR = B * N;
  gather_rows(OUT, long(kH) * 2, at<int>(I_SROWS), NR, OH, long(kH) * 2, kH * 2, s);
  if (head_nv && lmq.w && NR <= kDecodeRows) lin_forward_f32(lmq, OH, LH, NR, s);
  else gemm(kGemmDec, GemmOut{sh.lm_head, LH, VH, kEpiF32}, GemmAct{OH, kH}, NR, ws, s);
  DFL_CHK(s, "dfl.head");
  sample_cands(LH, NR, VH, sh.vocab_off, static_cast<SparseCand*>(REC), s);
  dfl::cand_pack(REC, NR, C16, s);
  const AgPiece pc{C16, C2, (long long)dfl::kTopK * 8, (long long)2 * dfl::kTopK * 8, 0, (long long)dfl::kTopK * 8,
                   dfl::kTopK * 8};
  sh.comm->gather_rows(&pc, 1, NR, s, false);
  dfl::cand_merge(C2, NR, IDS, UN, s);
  DFL_CHK(s, "dfl.cands");
  lin_forward(hpj, OH, HP, NR, s);
  dfl::edges(pred, succ, IDS, UN, HP, at<int>(I_ANCH), B, N, SC, s);
  DFL_CHK(s, "dfl.edges");
}

void Dflash::draft(const std::vector<SpecSeq*>& seqs, const bf16* aux, const std::vector<DflRows>& rows, Spec& spec,
                   const DflOpt& opt) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  if (seqs.size() != rows.size()) qlog::fail("dflash", "draft: %zu sequences, %zu row sets", seqs.size(), rows.size());
  const int B = int(seqs.size()), N = P.N, R = N + 1, NR = B * N;
  if (!B) return;
  if (B > P.S) qlog::fail("dflash", "draft: %d sequences", B);
  // P3303: the stopping rule cuts the drafts (calls of ≤ rule.solo sequences); given counts (opt.len) instead of it
  const bool ruled = !opt.len && opt.rule && B <= opt.rule->solo;
  if (opt.len && int(opt.len->size()) != B) qlog::fail("dflash", "draft: %zu counts for %d sequences", opt.len->size(), B);
  if (spec.ndraft() < N) qlog::fail("dflash", "draft: the round loop holds %d drafts a round, the block %d", spec.ndraft(), N);
  CUDA_CHECK(cudaEventRecord(P.ev0, s));
  P.ctx(aux, rows);
  bool anyq = false, anyg = false;
  int* ids = P.hat<int>(I_IDS);
  int* pos = P.hat<int>(I_POS);
  int* slr = P.hat<int>(I_SLOTR);
  uint64_t* ctr = P.hat<uint64_t>(I_CTR);
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    if (q.slot < 0 || q.slot >= P.S || rows[b].slot != q.slot)
      qlog::fail("dflash", "draft: slot %d / rows of slot %d", q.slot, rows[b].slot);
    if (rows[b].n > 0 && rows[b].pos0 + rows[b].n != q.pos)
      qlog::fail("dflash", "draft: slot %d rows %d + %d end ≠ q.pos %d", q.slot, rows[b].pos0, rows[b].n, q.pos);
    for (int j = 0; j < R; j++) {
      ids[b * R + j] = j ? kDflMask : q.last;
      pos[b * R + j] = q.pos + j;
      slr[b * R + j] = q.slot;
    }
    P.hat<int>(I_P0)[b] = q.pos, P.hat<int>(I_SLOTB)[b] = q.slot, P.hat<int>(I_ANCH)[b] = q.last;
    for (int t = 0; t < N; t++) P.hat<int>(I_SROWS)[b * N + t] = b * R + 1 + t;
    P.hat<float>(I_TEMP)[b] = q.temp, P.hat<int>(I_TOPK)[b] = q.top_k, P.hat<float>(I_TOPP)[b] = q.top_p;
    P.hat<float>(I_MINP)[b] = q.min_p, P.hat<uint64_t>(I_SEED)[b] = q.seed;
    const uint64_t nc = ++P.nonce[q.slot];  // ≥ 1: no draw shares a target draw's (or an earlier round's) counter
    for (int t = 0; t < N; t++) ctr[t * B + b] = uint64_t(uint32_t(q.pos + 1 + t)) | (nc << 32);
    anyq |= q.temp > 0.f;
    anyg |= !(q.temp > 0.f);
  }
  const bool gconf = ruled && opt.greedy && anyg;  // P809: a greedy row's q probability = its argmax's (the rule's input)
  CUDA_CHECK(cudaMemcpyAsync(P.din, P.hin, P.ioff[I_N], cudaMemcpyHostToDevice, s));
  P.block(B, R);
  P.cands(B, N);
  for (int t = 0; t < N; t++) {  // the walk: step t's q row, its draw and the draw's probability
    float* q = P.Q + size_t(t) * P.S * P.V;
    dfl::walk_row(P.SC, P.IDS, P.TOK + (t ? (t - 1) * B : 0), B, N, t, q, P.V, P.OLD + size_t(t) * P.S * dfl::kTopK, s);
    sample_rows(q, B, P.V, P.at<float>(I_TEMP), P.at<int>(I_TOPK), P.at<float>(I_TOPP), P.at<float>(I_MINP),
                P.at<uint64_t>(I_SEED), P.at<uint64_t>(I_CTR) + size_t(t) * B, P.TOK + t * B, P.PROB + t * B, s);
    if (gconf) greedy_conf_rows(q, B, P.V, P.at<float>(I_TEMP), P.TOK + t * B, P.PROB + t * B, s);
  }
  DFL_CHK(s, "dfl.walk");
  CUDA_CHECK(cudaMemcpyAsync(P.htok, P.TOK, size_t(NR) * 4, cudaMemcpyDeviceToHost, s));
  std::vector<int> nk(B, N);  // drafts each sequence keeps
  if (opt.len)
    for (int b = 0; b < B; b++) nk[b] = std::clamp((*opt.len)[b], 1, N);
  if (ruled) {
    // the rule (every rank the same values: the candidates are gathered, the draws and their probabilities the same)
    CUDA_CHECK(cudaMemcpyAsync(P.hprb, P.PROB, size_t(NR) * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    const SpecRule& rl = *opt.rule;
    std::vector<float> qp(N);
    for (int b = 0; b < B; b++) {
      const bool grd = !(seqs[b]->temp > 0.f);
      if (grd && !opt.greedy) continue;  // (greedy without P809: the whole block, as before)
      for (int i = 0; i < N; i++) qp[i] = P.hprb[size_t(i) * B + b];
      int n = 1;
      while (n < N && rl.next(qp.data(), n, N, grd)) n++;
      nk[b] = n;
    }
  }
  if (anyq) spec.qs_alloc();
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    Spec::QDraw& w = spec.qd[q.slot];
    w.prob = q.temp > 0.f;
    if (!w.prob) continue;
    w.t = q.temp, w.tp = q.top_p, w.mp = q.min_p, w.tk = q.top_k;
    // q rows of step t (b's row of the step block) → spec.qs[slot][t] (a slot's rows at spec's stride)
    CUDA_CHECK(cudaMemcpy2DAsync(spec.qs + size_t(q.slot) * spec.ndraft() * P.V, size_t(P.V) * 4, P.Q + size_t(b) * P.V,
                                 size_t(P.S) * P.V * 4, size_t(P.V) * 4, nk[b], cudaMemcpyDeviceToDevice, s));
  }
  CUDA_CHECK(cudaEventRecord(P.ev1, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaEventElapsedTime(&P.last_ms, P.ev0, P.ev1));
  P.last_B = B;
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    q.drafts.resize(nk[b]);
    q.conf.clear(), q.qp.clear();
    for (int t = 0; t < nk[b]; t++) q.drafts[t] = P.htok[t * B + b];
    if (ruled)
      for (int t = 0; t < nk[b]; t++) q.qp.push_back(P.hprb[size_t(t) * B + b]);
  }
}

// ---- tests ------------------------------------------------------------------------------------------------------------
const bf16* Dflash::t_out() const { return p_->OUT; }
const int* Dflash::t_ids() const { return p_->IDS; }
const float* Dflash::t_unary() const { return p_->UN; }
const float* Dflash::t_scores() const { return p_->SC; }
void Dflash::t_head(bool nv) {
  if (nv && !p_->lmq.w) qlog::fail("dflash", "t_head: no NVFP4 copy");
  p_->head_nv = nv;
}
void Dflash::t_w4(bool on) {
  if (on && !p_->L[0].q4[0].w) qlog::fail("dflash", "t_w4: no NVFP4 layer copies (P3300 at init)");
  p_->w4on = on;
}
double Dflash::t_last_ms() const { return p_->last_ms; }

}  // namespace glm53f
