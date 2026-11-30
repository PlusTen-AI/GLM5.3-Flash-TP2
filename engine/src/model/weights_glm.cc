// weights_glm.cc — loading GLM-5.3-Flash on this rank (tools/tensor_table.py rules, model/load_plan.md): every layer's
// weights through its kernel family's upload, the routed experts from the checkpoint's NVFP4 codes + csf scales (decoded
// at load, model/csf.h) packed for kernels/moe, the activation input_scales the W4A4 experts need (read from the
// table's rows directly: the loader table skips them), the embedding / lm_head vocab halves, the final norm (F32 stored
// → bf16 RN, the official bf16 parameter). Vision tower skipped.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>

#include "core/log.h"
#include "model/csf.h"
#include "model/layer.h"

namespace glm53f {

namespace {
const std::string P = "model.language_model.";

uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
template <class T>
T* dev_copy(const void* h, size_t bytes) {
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(bytes, 16)));
  CUDA_CHECK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
  return static_cast<T*>(d);
}
// a bf16 vector on the device (F32 stored: rounded to bf16 RN, the official bf16 parameter)
bf16* dev_bf16(const Weights& W, const std::string& n, size_t want) {
  const auto& ti = W.info(n);
  auto b = W.slice(n);
  std::vector<uint16_t> h;
  if (ti.dtype == "BF16") {
    h.resize(b.size() / 2);
    std::memcpy(h.data(), b.data(), b.size());
  } else if (ti.dtype == "F32") {
    h.resize(b.size() / 4);
    for (size_t i = 0; i < h.size(); i++) {
      float f;
      std::memcpy(&f, b.data() + 4 * i, 4);
      h[i] = f2bf(f);
    }
  } else {
    qlog::fail("load", "%s: dtype %s", n.c_str(), ti.dtype.c_str());
  }
  if (want && h.size() != want) qlog::fail("load", "%s: %zu elements, want %zu", n.c_str(), h.size(), want);
  return dev_copy<bf16>(h.data(), h.size() * 2);
}
template <class T>
T* dev_raw(const Weights& W, const std::string& n, const char* dtype, size_t want_bytes) {
  if (W.info(n).dtype != dtype) qlog::fail("load", "%s: dtype %s, want %s", n.c_str(), W.info(n).dtype.c_str(), dtype);
  auto b = W.slice(n);
  if (want_bytes && b.size() != want_bytes)
    qlog::fail("load", "%s: %zu bytes on this rank, want %zu", n.c_str(), b.size(), want_bytes);
  return dev_copy<T>(b.data(), b.size());
}

// The routed experts' activation input_scale (fp32 scalars; the table lists them with tp skip): [layer][expert][3]
// (gate, up, down), from the table's file / offset columns.
struct InputScales {
  std::vector<float> v;  // [kLayers][288][3]
  float at(int L, int e, int p) const { return v[(size_t(L) * moe::kE + e) * 3 + p]; }
};
InputScales read_input_scales(const std::string& dir, const std::string& table) {
  InputScales r;
  r.v.assign(size_t(kLayers) * moe::kE * 3, -1.f);
  std::ifstream f(table);
  if (!f) qlog::fail("load", "no tensor table: %s", table.c_str());
  std::string line;
  std::getline(f, line);
  std::vector<std::string> hdr;
  {
    std::istringstream is(line);
    std::string x;
    while (std::getline(is, x, '\t')) hdr.push_back(x);
  }
  auto col = [&](const char* n) {
    for (size_t i = 0; i < hdr.size(); i++)
      if (hdr[i] == n) return int(i);
    qlog::fail("load", "table has no %s column", n);
  };
  const int cn = col("name"), cf = col("file"), co = col("offset"), cd = col("dtype");
  struct Loc {
    std::string file;
    uint64_t off;
    size_t i;
  };
  std::vector<Loc> locs;
  const std::string tag = ".input_scale", ex = ".mlp.experts.";
  while (std::getline(f, line)) {
    if (line.find(tag) == std::string::npos || line.find(ex) == std::string::npos) continue;
    std::vector<std::string> v;
    std::istringstream is(line);
    std::string x;
    while (std::getline(is, x, '\t')) v.push_back(x);
    const std::string& n = v[cn];
    if (n.size() < tag.size() || n.compare(n.size() - tag.size(), tag.size(), tag)) continue;
    int L = -1, e = -1;
    char proj[16] = {};
    if (std::sscanf(n.c_str(), "model.language_model.layers.%d.mlp.experts.%d.%15[a-z]_proj.input_scale", &L, &e, proj) != 3)
      continue;
    if (L < 0 || L >= kLayers || e < 0 || e >= moe::kE || v[cd] != "F32") continue;
    const int p = !std::strcmp(proj, "gate") ? 0 : !std::strcmp(proj, "up") ? 1 : !std::strcmp(proj, "down") ? 2 : -1;
    if (p < 0) continue;
    locs.push_back(Loc{v[cf], std::stoull(v[co]), (size_t(L) * moe::kE + e) * 3 + p});
  }
  std::map<std::string, int> fds;
  for (const auto& l : locs) {
    auto it = fds.find(l.file);
    if (it == fds.end()) {
      const int fd = open((dir + "/" + l.file).c_str(), O_RDONLY);
      if (fd < 0) qlog::fail("load", "cannot open %s", l.file.c_str());
      it = fds.emplace(l.file, fd).first;
    }
    float x;
    if (pread(it->second, &x, 4, off_t(l.off)) != 4) qlog::fail("load", "%s: input_scale read", l.file.c_str());
    r.v[l.i] = x;
  }
  for (auto& [n, fd] : fds) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
  return r;
}

// One MoE layer's routed experts: weights + csf scales read on the load threads into mapped pinned staging, packed on
// the GPU (kernels/moe) in batches of kBatch experts.
constexpr int kBatch = 48;
struct Staging {
  uint8_t* h = nullptr;  // mapped pinned [kBatch][kPer]
  uint8_t* d = nullptr;  // its device address
  float* g = nullptr;    // weight_scale_2 [kBatch][3] (pinned)
  static constexpr size_t kGate = size_t(moe::kI) * 2048, kGateS = size_t(moe::kI) * 256;
  static constexpr size_t kDown = size_t(moe::kH) * 512, kDownS = size_t(moe::kH) * 64;
  static constexpr size_t kPer = 2 * kGate + 2 * kGateS + kDown + kDownS;
  void init() {
    CUDA_CHECK(cudaHostAlloc(&h, kBatch * kPer, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), h, 0));
    CUDA_CHECK(cudaHostAlloc(&g, kBatch * 3 * sizeof(float), cudaHostAllocDefault));
  }
  void free() {
    if (h) cudaFreeHost(h);
    if (g) cudaFreeHost(g);
    h = d = nullptr, g = nullptr;
  }
};

moe::MoeW* load_experts(const Weights& W, int L, const InputScales& is, Staging& st, bf16*& router, float*& bias,
                        cudaStream_t s) {
  const std::string m = P + "layers." + std::to_string(L) + ".mlp.";
  moe::MoeW* w = moe::moe_alloc(moe::kW4A4);
  router = dev_raw<bf16>(W, m + "gate.weight", "BF16", moe::kRouterBytes);
  bias = dev_raw<float>(W, m + "gate.e_score_correction_bias", "F32", size_t(moe::kE) * 4);
  moe::moe_set_router(w, router, bias, s);
  const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
  for (int e0 = 0; e0 < moe::kE; e0 += kBatch) {
    const int ne = std::min(kBatch, moe::kE - e0);
    std::vector<Weights::Job> jobs;
    std::vector<CsfJob> cj;
    for (int j = 0; j < ne; j++) {
      uint8_t* b = st.h + size_t(j) * Staging::kPer;
      const std::string x = m + "experts." + std::to_string(e0 + j) + ".";
      uint8_t* dst[3] = {b, b + Staging::kGate + Staging::kGateS, b + 2 * (Staging::kGate + Staging::kGateS)};
      const size_t wb[3] = {Staging::kGate, Staging::kGate, Staging::kDown};
      const size_t sb[3] = {Staging::kGateS, Staging::kGateS, Staging::kDownS};
      for (int q = 0; q < 3; q++) {
        const std::string n = x + proj[q];
        if (W.local_bytes(n + ".weight") != wb[q]) qlog::fail("load", "%s.weight: %llu bytes on this rank", n.c_str(),
                                                              (unsigned long long)W.local_bytes(n + ".weight"));
        int r = 0, c = 0;
        csf_local_shape(W, n, &r, &c);
        if (size_t(r) * c != sb[q]) qlog::fail("load", "%s scales: %d × %d", n.c_str(), r, c);
        jobs.push_back(Weights::Job{n + ".weight", dst[q]});
        jobs.push_back(Weights::Job{n + ".weight_scale_2", st.g + 3 * j + q});
        cj.push_back(CsfJob{n, dst[q] + wb[q]});
      }
    }
    W.read_many(jobs);
    csf_load_many(W, cj);
    for (int j = 0; j < ne; j++) {
      const uint8_t* b = st.d + size_t(j) * Staging::kPer;
      moe::ExpertSrc src{};
      src.gate = b, src.gate_s = b + Staging::kGate;
      src.up = b + Staging::kGate + Staging::kGateS, src.up_s = src.up + Staging::kGate;
      src.down = b + 2 * (Staging::kGate + Staging::kGateS), src.down_s = src.down + Staging::kDown;
      src.ld_gate = src.ld_up = 2048, src.ld_gate_s = src.ld_up_s = 256, src.ld_down = 512, src.ld_down_s = 64;
      src.g_gate = st.g[3 * j], src.g_up = st.g[3 * j + 1], src.g_down = st.g[3 * j + 2];
      moe::moe_pack_expert(w, e0 + j, src, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));  // (the staging is reused)
  }
  std::vector<float> gu(size_t(moe::kE) * 2), dn(moe::kE);
  for (int e = 0; e < moe::kE; e++) {
    gu[2 * e] = is.at(L, e, 0), gu[2 * e + 1] = is.at(L, e, 1), dn[e] = is.at(L, e, 2);
    if (!(gu[2 * e] > 0.f && gu[2 * e + 1] > 0.f && dn[e] > 0.f))
      qlog::fail("load", "layer %d expert %d: input_scale missing (%g %g %g)", L, e, gu[2 * e], gu[2 * e + 1], dn[e]);
  }
  moe::moe_set_input_scales(w, gu.data(), dn.data(), s);
  return w;
}
}  // namespace

void Engine::load() {
  const Weights& W = *w_;
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  // MODEL shapes the kernels assume (config.json values seen through the checkpoint's shapes)
  {
    const auto& e = W.info(P + "embed_tokens.weight");
    if (e.shape.size() != 2 || e.shape[0] != kVocab || e.shape[1] != kHidden)
      qlog::fail("load", "embed_tokens %lld × %lld, want %d × %d", (long long)e.shape[0], (long long)e.shape[1], kVocab,
                 kHidden);
    const auto& r = W.info(P + "layers.3.mlp.gate.weight");
    if (r.shape[0] != moe::kE) qlog::fail("load", "router rows %lld, want %d", (long long)r.shape[0], moe::kE);
  }
  const InputScales is = read_input_scales(c_.model_dir, c_.table);
  Staging st;
  st.init();
  L_.resize(kLayers);
  size_t dev0 = 0, dev1 = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&dev0, &tot));
  for (int L = 0; L < kLayers; L++) {
    auto w = std::make_unique<LayerW>();
    w->L = L, w->dsa = is_dsa(L), w->moe = !is_dense(L);
    const std::string pre = P + "layers." + std::to_string(L) + ".", a = pre + "self_attn.", m = pre + "mlp.";
    w->mix_attn = mhc::upload(W, pre, false, L == 0);
    w->mix_ffn = mhc::upload(W, pre, true, false);
    if (w->dsa) {
      w->qkva = gemm_upload(W, {a + "q_a_proj.weight", a + "kv_a_proj_with_mqa.weight"});
      w->qb = gemm_upload(W, {a + "q_b_proj.weight"});
      w->dso = gemm_upload(W, {a + "o_proj.weight"});
      if (w->qkva.fmt != kGemmFp8b || w->qkva.n != 2048 || w->qb.n != 8192 || w->qb.k != 1536 || w->dso.k != 8192)
        qlog::fail("load", "layer %d: DSA projection shapes", L);
      w->qa_norm = dev_bf16(W, a + "q_a_layernorm.weight", 1536);
      w->kva_norm = dev_bf16(W, a + "kv_a_layernorm.weight", 512);
      w->kvb = dev_raw<bf16>(W, a + "kv_b_proj.weight", "BF16", size_t(16384) * 512 * 2);
      const std::string i = a + "indexer.";
      w->iwq = lin_upload(W, {i + "wq_b.weight"});
      w->iwk = lin_upload(W, {i + "wk.weight"});
      w->igate = lin_upload(W, {i + "index_kpool_compress_gate"});
      w->idx.wp = dev_raw<bf16>(W, i + "weights_proj.weight", "BF16", size_t(32) * 4096 * 2);
      w->idx.ln_w = dev_bf16(W, i + "k_norm.weight", 128);
      w->idx.ln_b = dev_bf16(W, i + "k_norm.bias", 128);
      w->idx.ape = dev_bf16(W, i + "index_kpool_compress_ape", 4 * 128);
    } else {
      w->qkv = gemm_upload(W, {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
      w->o = gemm_upload(W, {a + "o_proj.weight"});
      if (w->qkv.fmt != kGemmMxfp8A8 || w->qkv.n != kKdaQKV || w->o.k != kKdaP) qlog::fail("load", "layer %d: KDA shapes", L);
      w->b = lin_upload(W, {a + "b_proj.weight"});
      w->fa = lin_upload(W, {a + "f_a_proj.weight"});
      w->fb = lin_upload(W, {a + "f_b_proj.weight"});
      w->ga = lin_upload(W, {a + "g_a_proj.weight"});
      w->gb = lin_upload(W, {a + "g_b_proj.weight"});
      if (w->b.n != kKdaH || w->fa.n != 128 || w->fb.n != kKdaP || w->gb.n != kKdaP) qlog::fail("load", "layer %d: KDA gates", L);
      w->kda = kda_upload(W, L);
    }
    if (w->moe) {
      w->gu = gemm_upload(W, {m + "shared_experts.gate_proj.weight", m + "shared_experts.up_proj.weight"}, 1);
      w->down = gemm_upload(W, {m + "shared_experts.down_proj.weight"});
      if (w->gu.fmt != kGemmFp8b || w->gu.n != 2048 || w->down.k != 1024) qlog::fail("load", "layer %d: shared expert", L);
      w->experts = load_experts(W, L, is, st, w->router, w->bias, s_);
    } else {
      w->gu = gemm_upload(W, {m + "gate_proj.weight", m + "up_proj.weight"}, 1);
      w->down = gemm_upload(W, {m + "down_proj.weight"});
      if (w->gu.fmt != kGemmMxfp8A8 || w->gu.n != 12288 || w->down.k != 6144) qlog::fail("load", "layer %d: dense MLP", L);
    }
    L_[L] = std::move(w);
    if (L % 8 == 7 || L == kLayers - 1) qlog::info("load", "layer %d · %.0f s", L, secs());
  }
  st.free();
  emb_ = dev_raw<bf16>(W, P + "embed_tokens.weight", "BF16", size_t(kVocabHalf) * kHidden * 2);
  norm_w_ = dev_bf16(W, P + "norm.weight", kHidden);
  lm_ = gemm_upload(W, {"lm_head.weight"});
  if (lm_.n != kVocabHalf || lm_.k != kHidden || lm_.fmt != kGemmMxfp8A8) qlog::fail("load", "lm_head shape");
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemGetInfo(&dev1, &tot));
  W.drop_cache();
  qlog::ok("load", "rank %d · %.1f GiB on the device · %.0f s", c_.rank, double(dev0 - dev1) / (1 << 30), secs());
}

}  // namespace glm53f
