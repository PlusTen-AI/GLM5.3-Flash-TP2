// vision.cc — the GLM-5.3-Flash vision tower (vision.h has the forward and its sources).
#include "model/vision.h"

#include <cstring>
#include <stdexcept>

#include "core/log.h"

namespace glm53f {

namespace {
const std::string V = "model.visual.";
constexpr float kBlockEps = 1e-6f;  // upstream _VISION_RMS_NORM_EPS (the trained value; the config's 1e-5 is not used)
constexpr float kPostEps = 1e-5f;   // post_layernorm: vision_config.rms_norm_eps
constexpr int kDepth = 24;
const double kMean[3] = {0.48145466, 0.4578275, 0.40821073};  // processor_config.json image_mean / image_std
const double kStd[3] = {0.26862954, 0.26130258, 0.27577711};

std::vector<uint8_t> bytes_of(const Weights& W, const std::string& n, const char* dtype, size_t want) {
  const auto& ti = W.info(n);
  if (ti.dtype != dtype) qlog::fail("vision", "%s: dtype %s, want %s", n.c_str(), ti.dtype.c_str(), dtype);
  auto b = W.slice(n);
  if (want && b.size() != want) qlog::fail("vision", "%s: %zu bytes, want %zu", n.c_str(), b.size(), want);
  return b;
}
float f32_of(const Weights& W, const std::string& n) {
  auto b = bytes_of(W, n, "F32", 4);
  float f;
  std::memcpy(&f, b.data(), 4);
  return f;
}
}  // namespace

void* Vision::dev(size_t bytes, bool weight) {
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(bytes, 16)));
  allocs_.push_back(d);
  (weight ? wbytes_ : abytes_) += bytes;
  return d;
}

// one W4A16 NVFP4 linear (mats: 1 matrix, or gate + up → glu), its biases when `bias` names a suffix
vis::VLin Vision::nvfp4(const Weights& W, const std::vector<std::string>& mats, const std::string& bias, int n_out) {
  const int nm = int(mats.size());
  const auto sh = W.local_shape(mats[0] + ".weight");
  const int rows = int(sh[0]), k = int(sh[1]) * 2;
  const int n = rows * nm;
  if (n != n_out * (nm == 2 ? 2 : 1)) qlog::fail("vision", "%s: %d rows", mats[0].c_str(), rows);
  std::vector<std::vector<uint8_t>> c(nm), sc(nm);
  std::vector<const uint8_t*> cp(nm), sp(nm);
  std::vector<float> a2(nm);
  std::vector<std::vector<uint8_t>> bb(nm);
  for (int m = 0; m < nm; m++) {
    c[m] = bytes_of(W, mats[m] + ".weight", "U8", size_t(rows) * k / 2);
    sc[m] = bytes_of(W, mats[m] + ".weight_scale", "F8_E4M3", size_t(rows) * k / 16);
    a2[m] = 128.f * f32_of(W, mats[m] + ".weight_scale_2");  // the 2^7 the dequant leaves on the sum (exact)
    if (!bias.empty()) bb[m] = bytes_of(W, mats[m] + bias, "BF16", size_t(rows) * 2);
    cp[m] = c[m].data(), sp[m] = sc[m].data();
  }
  vis::VLin L;
  L.fmt = vis::kWNvfp4, L.n = n, L.k = k, L.glu = nm == 2;
  std::vector<uint8_t> w(vis::vlin_wbytes(L.fmt, n, k)), s(vis::vlin_sbytes(L.fmt, n, k));
  vis::vlin_pack_nvfp4(n, k, nm, cp.data(), sp.data(), w.data(), s.data());
  std::vector<float> al(n), bi(n, 0.f);
  for (int f = 0; f < n; f++) {
    const int T = f / 8, g = f % 8, m = nm == 2 ? T & 1 : 0, r = (nm == 2 ? T >> 1 : T) * 8 + g;
    al[f] = a2[m];
    if (!bias.empty()) {
      uint16_t u;
      std::memcpy(&u, bb[m].data() + 2 * size_t(r), 2);
      uint32_t x = uint32_t(u) << 16;
      std::memcpy(&bi[f], &x, 4);
    }
  }
  L.w = static_cast<uint8_t*>(dev(w.size(), true));
  L.s = static_cast<uint8_t*>(dev(s.size(), true));
  L.alpha = static_cast<float*>(dev(n * 4, true));
  L.bias = static_cast<float*>(dev(n * 4, true));
  CUDA_CHECK(cudaMemcpy(L.w, w.data(), w.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(L.s, s.data(), s.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(L.alpha, al.data(), n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(L.bias, bi.data(), n * 4, cudaMemcpyHostToDevice));
  return L;
}

Vision::Vision(const Weights& W, cudaStream_t s, const VisionCfg& c) : c_(c), s_(s) {
  norm_.resize(3 * 256);
  {  // smg PixelNorm::table_f32 with do_rescale + do_normalize: (v − f32(mean)·f32(1/rescale)) / (f32(std)·f32(…))
    const float into = float(1.0 / (1.0 / 255.0));
    for (int ch = 0; ch < 3; ch++) {
      const float off = float(kMean[ch]) * into, div = float(kStd[ch]) * into;
      for (int v = 0; v < 256; v++) norm_[ch * 256 + v] = (float(v) * 1.f - off) / div;
    }
  }
  const std::string pe = V + "patch_embed.proj.weight";
  on_ = W.has(pe) && W.local_bytes(pe) > 0;
  if (!on_) return;
  if (c_.max_patches % 128 || c_.max_patches <= 0 || c_.mlp_rows % 128 || c_.stage_rows <= 0)
    qlog::fail("vision", "cfg max_patches %d mlp_rows %d", c_.max_patches, c_.mlp_rows);
  auto bf = [&](const std::string& n, size_t elems) {
    auto b = bytes_of(W, n, "BF16", elems * 2);
    bf16* d = static_cast<bf16*>(dev(b.size(), true));
    CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
    return d;
  };
  // patch embed: Conv3d [1024, 3, 2, 14, 14] = [1024][1176] (c, t, y, x — the processor's patch order), K padded
  {
    auto w = bytes_of(W, pe, "BF16", size_t(vis::kDim) * vis::kPatch * 2);
    auto b = bytes_of(W, V + "patch_embed.proj.bias", "BF16", vis::kDim * 2);
    patch_.fmt = vis::kWBf16, patch_.n = vis::kDim, patch_.k = vis::kPatchK;
    std::vector<uint8_t> pk(vis::vlin_wbytes(vis::kWBf16, vis::kDim, vis::kPatchK));
    vis::vlin_pack_bf16(vis::kDim, vis::kPatchK, vis::kPatch, reinterpret_cast<const uint16_t*>(w.data()), pk.data());
    std::vector<float> al(vis::kDim, 1.f), bi(vis::kDim);
    for (int f = 0; f < vis::kDim; f++) {
      uint32_t x = uint32_t(reinterpret_cast<const uint16_t*>(b.data())[f]) << 16;
      std::memcpy(&bi[f], &x, 4);
    }
    patch_.w = static_cast<uint8_t*>(dev(pk.size(), true));
    patch_.alpha = static_cast<float*>(dev(vis::kDim * 4, true));
    patch_.bias = static_cast<float*>(dev(vis::kDim * 4, true));
    CUDA_CHECK(cudaMemcpy(patch_.w, pk.data(), pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(patch_.alpha, al.data(), vis::kDim * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(patch_.bias, bi.data(), vis::kDim * 4, cudaMemcpyHostToDevice));
  }
  B_.resize(kDepth);
  for (int i = 0; i < kDepth; i++) {
    const std::string p = V + "blocks." + std::to_string(i) + ".";
    Block& b = B_[i];
    b.n1 = bf(p + "norm1.weight", vis::kDim), b.n2 = bf(p + "norm2.weight", vis::kDim);
    b.qn = bf(p + "attn.q_norm.weight", vis::kHeadDim), b.kn = bf(p + "attn.k_norm.weight", vis::kHeadDim);
    b.qkv = gemm_upload(W, {p + "attn.qkv.weight"});
    b.proj = gemm_upload(W, {p + "attn.proj.weight"});
    if (b.qkv.fmt != kGemmMxfp8A8 || b.qkv.n != 3 * vis::kDim || b.proj.n != vis::kDim)
      qlog::fail("vision", "block %d attention: fmt %d, %d / %d rows", i, b.qkv.fmt, b.qkv.n, b.proj.n);
    b.qkv_b = bf(p + "attn.qkv.bias", 3 * vis::kDim), b.proj_b = bf(p + "attn.proj.bias", vis::kDim);
    b.gate_up = nvfp4(W, {p + "mlp.gate_proj", p + "mlp.up_proj"}, ".bias", vis::kInter);
    b.down = nvfp4(W, {p + "mlp.down_proj"}, ".bias", vis::kDim);
  }
  post_w_ = bf(V + "post_layernorm.weight", vis::kDim);
  // downsample: Conv2d [4096, 1024, 2, 2] → [4096][(i·2 + j)·1024 + c] (the 2 × 2 block's 4 consecutive patch rows)
  {
    auto w = bytes_of(W, V + "downsample.weight", "BF16", size_t(vis::kOut) * 4096 * 2);
    auto b = bytes_of(W, V + "downsample.bias", "BF16", vis::kOut * 2);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(w.data());
    std::vector<uint16_t> re(size_t(vis::kOut) * 4096);
    for (int o = 0; o < vis::kOut; o++)
      for (int ch = 0; ch < vis::kDim; ch++)
        for (int ij = 0; ij < 4; ij++) re[size_t(o) * 4096 + ij * vis::kDim + ch] = src[(size_t(o) * vis::kDim + ch) * 4 + ij];
    downs_.fmt = vis::kWBf16, downs_.n = vis::kOut, downs_.k = 4096;
    std::vector<uint8_t> pk(vis::vlin_wbytes(vis::kWBf16, vis::kOut, 4096));
    vis::vlin_pack_bf16(vis::kOut, 4096, 4096, re.data(), pk.data());
    std::vector<float> al(vis::kOut, 1.f), bi(vis::kOut);
    for (int f = 0; f < vis::kOut; f++) {
      uint32_t x = uint32_t(reinterpret_cast<const uint16_t*>(b.data())[f]) << 16;
      std::memcpy(&bi[f], &x, 4);
    }
    downs_.w = static_cast<uint8_t*>(dev(pk.size(), true));
    downs_.alpha = static_cast<float*>(dev(vis::kOut * 4, true));
    downs_.bias = static_cast<float*>(dev(vis::kOut * 4, true));
    CUDA_CHECK(cudaMemcpy(downs_.w, pk.data(), pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(downs_.alpha, al.data(), vis::kOut * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(downs_.bias, bi.data(), vis::kOut * 4, cudaMemcpyHostToDevice));
  }
  mproj_ = nvfp4(W, {V + "merger.proj"}, "", vis::kOut);
  ln_w_ = bf(V + "merger.post_projection_norm.weight", vis::kOut);
  ln_b_ = bf(V + "merger.post_projection_norm.bias", vis::kOut);
  mgu_ = nvfp4(W, {V + "merger.gate_proj", V + "merger.up_proj"}, "", vis::kMergeInter);
  mdown_ = nvfp4(W, {V + "merger.down_proj"}, "", vis::kOut);
  cos_ = static_cast<bf16*>(dev(size_t(vis::kRopeMax) * 16 * 2, true));
  sin_ = static_cast<bf16*>(dev(size_t(vis::kRopeMax) * 16 * 2, true));
  vis::vis_rope_table(cos_, sin_, s_);
  // workspaces (vision.h: sizes from the cfg)
  const size_t R = size_t(c_.max_patches), C = size_t(c_.mlp_rows);
  d_patch_ = static_cast<uint8_t*>(dev(R * vis::kPatch, false));
  d_norm_ = static_cast<float*>(dev(3 * 256 * 4, false));
  R_ = static_cast<bf16*>(dev(R * vis::kDim * 2, false));
  N_ = static_cast<bf16*>(dev(R * vis::kDim * 2, false));
  Q3_ = static_cast<bf16*>(dev(R * 3 * vis::kDim * 2, false));
  H_ = static_cast<bf16*>(dev(C * vis::kInter * 2, false));
  out_ = static_cast<bf16*>(dev(R / 4 * vis::kOut * 2, false));
  stage_ = static_cast<bf16*>(dev(size_t(c_.stage_rows) * vis::kOut * 2, false));
  d_pos_ = static_cast<short2*>(dev(R * sizeof(short2), false));
  tiles_cap_ = int(R / 4 + R / 64 + 16);
  d_tiles_ = static_cast<int*>(dev(size_t(tiles_cap_) * 16, false));
  gws_ = gemm_ws_alloc(int(R), vis::kDim, 0);
  abytes_ += R * vis::kDim + R / 32 * 4;  // (the GEMM act-quant rows, gemm_ws_alloc's)
  set_norm(norm_.data());
  CUDA_CHECK(cudaStreamSynchronize(s_));
  qlog::info("vision", "tower on this rank · weights %.2f GiB · workspaces %.2f GiB (%d patches a call)",
             wbytes_ / double(1 << 30), abytes_ / double(1 << 30), c_.max_patches);
}

Vision::~Vision() {
  if (on_) gemm_ws_free(gws_);
  for (int i = 0; i < int(B_.size()); i++) gemm_free(B_[i].qkv), gemm_free(B_[i].proj);
  for (void* p : allocs_) cudaFree(p);
}

void Vision::set_norm(const float* table) {
  if (table != norm_.data()) std::memcpy(norm_.data(), table, 3 * 256 * 4);
  if (on_) CUDA_CHECK(cudaMemcpyAsync(d_norm_, norm_.data(), 3 * 256 * 4, cudaMemcpyHostToDevice, s_));
}

void Vision::tap(const char* name, const bf16* src, long rows, long cols) {
  if (!taps_) return;
  Tap* t = nullptr;
  for (auto& [n, x] : taps_v_)
    if (n == name) t = &x;
  const size_t bytes = size_t(rows) * cols * 2;
  if (!t || size_t(t->shape[0]) * t->shape[1] * 2 < bytes) {
    if (t && t->d) cudaFree(t->d);
    if (!t) taps_v_.push_back({name, Tap{}}), t = &taps_v_.back().second;
    CUDA_CHECK(cudaMalloc(&t->d, bytes));
  }
  t->shape = {rows, cols};
  CUDA_CHECK(cudaMemcpyAsync(t->d, src, bytes, cudaMemcpyDeviceToDevice, s_));
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::encode(const uint8_t* patches, const std::vector<VisGrid>& g) {
  if (!on_) throw std::invalid_argument("vision: this rank does not hold the tower");
  long P = 0;
  std::vector<int> seq;
  for (const auto& x : g) {
    if (x.t <= 0 || x.h <= 0 || x.w <= 0 || x.h % 2 || x.w % 2 || x.h > vis::kRopeMax || x.w > vis::kRopeMax)
      throw std::invalid_argument("vision: grid " + std::to_string(x.t) + "×" + std::to_string(x.h) + "×" +
                                  std::to_string(x.w));
    for (int t = 0; t < x.t; t++) seq.push_back(x.h * x.w);
    P += long(x.t) * x.h * x.w;
  }
  if (P <= 0 || P > c_.max_patches)
    throw std::invalid_argument("vision: " + std::to_string(P) + " patches a call (max " +
                                std::to_string(c_.max_patches) + ")");
  const int Pi = int(P), P4 = Pi / 4, D = vis::kDim;
  // host-built: each patch's (row, column) in its grid (the processor's merge-block order), the attention tiles
  std::vector<short2> pos(P);
  {
    size_t i = 0;
    for (const auto& x : g)
      for (int t = 0; t < x.t; t++)
        for (int br = 0; br < x.h / 2; br++)
          for (int bc = 0; bc < x.w / 2; bc++)
            for (int mh = 0; mh < 2; mh++)
              for (int mw = 0; mw < 2; mw++) pos[i++] = make_short2(short(2 * br + mh), short(2 * bc + mw));
  }
  std::vector<int> tiles(size_t(tiles_cap_) * 4);
  const int nt = vit::attn_tiles(seq.data(), int(seq.size()), tiles.data(), tiles_cap_);
  CUDA_CHECK(cudaMemcpyAsync(d_patch_, patches, size_t(P) * vis::kPatch, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos.data(), size_t(P) * sizeof(short2), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_tiles_, tiles.data(), size_t(nt) * 16, cudaMemcpyHostToDevice, s_));
  // pixels → patch embed → the residual stream R_
  vis::vis_pixels(d_patch_, d_norm_, Q3_, vis::kPatchK, Pi, s_);
  tap("pixels", Q3_, P, vis::kPatchK);
  vis::vis_gemm(patch_, Q3_, vis::kPatchK, Pi, R_, D, vis::kEpiBf16, s_);
  tap("embed", R_, P, D);
  bf16* A = Q3_;                    // proj out [P][1024] (the qkv rows are consumed by then)
  bf16* Dn = Q3_ + size_t(c_.max_patches) * D;  // MLP down out [P][1024]
  for (int i = 0; i < kDepth; i++) {
    Block& b = B_[i];
    vis::vis_add_rms(i ? Dn : nullptr, R_, b.n1, kBlockEps, N_, Pi, s_);
    if (taps_ && i == 1) tap("block0", R_, P, D);
    {
      GemmOut o;
      o.L = &b.qkv, o.y = Q3_, o.ldy = 3 * D, o.epi = kEpiAdd, o.e = b.qkv_b, o.lde = 0;
      GemmAct a;
      a.x = N_, a.ldx = D;
      gemm(kGemmPrefill, o, a, Pi, gws_, s_);
    }
    vis::vis_qk_rope(Q3_, Pi, b.qn, b.kn, d_pos_, cos_, sin_, s_);
    vit::attn(vis::kVitShape, Q3_, N_, d_tiles_, nt, s_);
    {
      GemmOut o;
      o.L = &b.proj, o.y = A, o.ldy = D, o.epi = kEpiAdd, o.e = b.proj_b, o.lde = 0;
      GemmAct a;
      a.x = N_, a.ldx = D;
      gemm(kGemmPrefill, o, a, Pi, gws_, s_);
    }
    vis::vis_add_rms(A, R_, b.n2, kBlockEps, N_, Pi, s_);
    for (int r0 = 0; r0 < Pi; r0 += c_.mlp_rows) {
      const int m = std::min(c_.mlp_rows, Pi - r0);
      vis::vis_gemm(b.gate_up, N_ + size_t(r0) * D, D, m, H_, vis::kInter, vis::kEpiGlu, s_);
      vis::vis_gemm(b.down, H_, vis::kInter, m, Dn + size_t(r0) * D, D, vis::kEpiBf16, s_);
    }
  }
  vis::vis_add_rms(Dn, R_, post_w_, kPostEps, N_, Pi, s_);
  if (taps_) tap("block23", R_, P, D), tap("post", N_, P, D);
  // merger on P/4 rows of 4096 (N_ viewed [P/4][4 · 1024])
  bf16* M1 = Q3_;
  bf16* M2 = Q3_ + size_t(c_.max_patches / 4) * vis::kOut;
  vis::vis_gemm(downs_, N_, 4 * D, P4, M1, vis::kOut, vis::kEpiBf16, s_);
  tap("merge_in", M1, P4, vis::kOut);
  vis::vis_gemm(mproj_, M1, vis::kOut, P4, M2, vis::kOut, vis::kEpiBf16, s_);
  vis::vis_ln_gelu(M2, ln_w_, ln_b_, M1, P4, s_);
  const int mc = (c_.mlp_rows * vis::kInter / vis::kMergeInter) / 128 * 128;
  for (int r0 = 0; r0 < P4; r0 += mc) {
    const int m = std::min(mc, P4 - r0);
    vis::vis_gemm(mgu_, M1 + size_t(r0) * vis::kOut, vis::kOut, m, H_, vis::kMergeInter, vis::kEpiGlu, s_);
    vis::vis_gemm(mdown_, H_, vis::kMergeInter, m, out_ + size_t(r0) * vis::kOut, vis::kOut, vis::kEpiBf16, s_);
  }
  out_n_ = P4;
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host vectors above)
}

void Vision::stage(int r0, int n, int d0) {
  if (!on_) return;
  if (r0 < 0 || n < 0 || r0 + n > out_n_ || d0 < 0 || d0 + n > c_.stage_rows)
    throw std::invalid_argument("vision: stage rows out of range");
  if (n)
    CUDA_CHECK(cudaMemcpyAsync(stage_ + size_t(d0) * vis::kOut, out_ + size_t(r0) * vis::kOut,
                               size_t(n) * vis::kOut * 2, cudaMemcpyDeviceToDevice, s_));
}

}  // namespace glm53f
