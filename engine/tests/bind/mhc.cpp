// Test binding for the mHC family (engine/src/kernels/mhc/mhc.cu): mixers from host tensors (synthetic or checkpoint),
// pre / post + pre / layer-0 pre / head on copies of the inputs, the base switch, workspace poisoning, CUDA-event
// timing over a rotation of mixers (cold fn: more mixers than L2).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/mhc/mhc.h"
#include "model/patches.h"

namespace mh = glm53f::mhc;

namespace {
std::vector<mh::MhcW> g_m;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
glm53f::bf16* bp(const torch::Tensor& t) { return reinterpret_cast<glm53f::bf16*>(t.data_ptr()); }

// fn bf16 [24, 16384] (CPU), base fp32 [24], scale fp32 [3], norm bf16 or fp32 [4096]; broadcast: layer 0's attention
int upload(torch::Tensor fn, torch::Tensor base, torch::Tensor scale, torch::Tensor norm, bool broadcast) {
  fn = fn.contiguous().cpu(), base = base.contiguous().cpu().to(torch::kFloat32);
  scale = scale.contiguous().cpu().to(torch::kFloat32), norm = norm.contiguous().cpu();
  TORCH_CHECK(fn.scalar_type() == torch::kBFloat16 && fn.numel() == 24 * 16384, "fn bf16 [24, 16384]");
  const bool nf32 = norm.scalar_type() == torch::kFloat32;
  g_m.push_back(mh::upload_host(reinterpret_cast<const uint16_t*>(fn.data_ptr()), base.data_ptr<float>(),
                                scale.data_ptr<float>(), norm.data_ptr(), nf32, broadcast));
  return int(g_m.size()) - 1;
}

void reserve(int rows) { mh::reserve(rows); }
void set_patch(const std::string& name, bool on) { glm53f::patch::set(name, on); }
void force_base(bool on) { mh::force_base(on); }
void poison() { cudaMemsetAsync(mh::workspace(), 0xff, mh::workspace_bytes(), cur()); }  // NaN partials

// what: 0 pre (R), 1 post + pre (in = out), 2 layer-0 pre (in = e; R written)
void call(int what, int kind, int h, const torch::Tensor& in, torch::Tensor& R, torch::Tensor& post, torch::Tensor& comb,
          torch::Tensor& inp, cudaStream_t s) {
  const int M = int(R.size(0));
  const auto k = kind ? mh::Kind::prefill : mh::Kind::dec;
  float *po = post.data_ptr<float>(), *co = comb.data_ptr<float>();
  switch (what) {
    case 0: mh::pre(g_m.at(h), bp(R), M, po, co, bp(inp), k, s); break;
    case 1: mh::post_pre(g_m.at(h), bp(in), bp(R), M, po, co, bp(inp), k, s); break;
    default: mh::pre_embed(g_m.at(h), bp(in), bp(R), M, po, co, bp(inp), k, s); break;
  }
}

// inputs copied; returns R', post, comb, inp. R [M, 16384] bf16 (what 2: only its shape matters), in [M, 4096] bf16
std::vector<torch::Tensor> run(int what, int kind, int h, torch::Tensor in, torch::Tensor R, torch::Tensor post,
                               torch::Tensor comb) {
  const int M = int(R.size(0));
  auto Ro = R.clone(), po = post.clone(), co = comb.clone();
  auto inp = torch::full({M, 4096}, -1.0, R.options());
  call(what, kind, h, in, Ro, po, co, inp, cur());
  return {Ro, po, co, inp};
}

// the row-range entries on copies: each (r0, n) of `ranges` in turn on the same buffers (rows outside every range keep
// the inputs / −1); what 1 post + pre, 2 layer-0 pre; returns R', post, comb, inp
std::vector<torch::Tensor> run_rows(int what, int kind, int h, torch::Tensor in, torch::Tensor R, torch::Tensor post,
                                    torch::Tensor comb, const std::vector<int>& ranges) {
  const int M = int(R.size(0));
  auto Ro = R.clone(), po = post.clone(), co = comb.clone();
  auto inp = torch::full({M, 4096}, -1.0, R.options());
  const auto k = kind ? mh::Kind::prefill : mh::Kind::dec;
  const mh::Step st{bp(in), bp(Ro), po.data_ptr<float>(), co.data_ptr<float>(), bp(inp)};
  for (size_t i = 0; i + 1 < ranges.size(); i += 2) {
    if (what == 1) mh::post_pre_rows(g_m.at(h), st, ranges[i], ranges[i + 1], k, cur());
    else mh::pre_embed_rows(g_m.at(h), st, ranges[i], ranges[i + 1], k, cur());
  }
  return {Ro, po, co, inp};
}

// last post + contract (+ final norm when norm has 4096 elements): returns h, R'
std::vector<torch::Tensor> head(torch::Tensor out, torch::Tensor R, torch::Tensor post, torch::Tensor comb,
                                torch::Tensor norm) {
  const int M = int(R.size(0));
  auto Ro = torch::empty_like(R);
  auto h = torch::empty({M, 4096}, R.options());
  mh::head(bp(out), bp(R), post.data_ptr<float>(), comb.data_ptr<float>(), M, bp(Ro),
           norm.numel() == 4096 ? bp(norm) : nullptr, bp(h), cur());
  return {h, Ro};
}

// µs per call of each rep (a rep = one call per handle, in order; inputs restored before each rep, outside the timing)
std::vector<double> bench(int what, int kind, const std::vector<int>& hs, torch::Tensor in, torch::Tensor R,
                          torch::Tensor post, torch::Tensor comb, int reps) {
  const int M = int(R.size(0));
  auto st = cur();
  auto inp = torch::empty({M, 4096}, R.options());
  auto Rs = R.clone(), ps = post.clone(), cs = comb.clone();
  for (int h : hs) call(what, kind, h, in, Rs, ps, cs, inp, st);  // warm-up
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  std::vector<double> r;
  for (int i = 0; i < reps; i++) {
    Rs.copy_(R), ps.copy_(post), cs.copy_(comb);
    cudaEventRecord(e0, st);
    for (int h : hs) call(what, kind, h, in, Rs, ps, cs, inp, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    r.push_back(ms * 1000.0 / hs.size());
  }
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return r;
}

std::vector<int64_t> device() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  return {p.multiProcessorCount, p.l2CacheSize, (int64_t)p.sharedMemPerMultiprocessor, (int64_t)p.sharedMemPerBlockOptin};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("upload", &upload);
  m.def("reserve", &reserve);
  m.def("set_patch", &set_patch);
  m.def("run_rows", &run_rows);
  m.def("force_base", &force_base);
  m.def("poison", &poison);
  m.def("run", &run);
  m.def("head", &head);
  m.def("bench", &bench);
  m.def("device", &device);
}
