// Test binding for the format GEMM family (engine/src/kernels/gemm): make from host bytes, the fp8b activation
// quantization, a call (dec / prefill kind, ≤ 3 weights on one activation, any epilogue), the path a call takes, and
// ms per call (CUDA events around back-to-back calls; cold: rotating over weight copies that exceed L2 several times).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "kernels/gemm/gemm.h"
#include "model/patches.h"

namespace {
using namespace glm53f;
std::vector<GemmLin> g_lin;
GemmWs g_ws;

GemmWs& ws() {
  if (!g_ws.q) g_ws = gemm_ws_alloc(8192, 8192, 8192);
  return g_ws;
}
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w uint8 [n, k] (cpu, e4m3 bytes); s: mxfp8 one uint8 [n, k/32], fp8b one fp32 [cdiv(part,128), k/128] per part
int make(int fmt, torch::Tensor w, std::vector<torch::Tensor> s, std::vector<int64_t> parts, int glu, int split) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2);
  w = w.contiguous();
  std::vector<const void*> sp;
  for (auto& t : s) {
    TORCH_CHECK(t.device().is_cpu());
    t = t.contiguous();
    sp.push_back(t.data_ptr());
  }
  std::vector<int> pp(parts.begin(), parts.end());
  g_lin.push_back(gemm_make(fmt, int(w.size(0)), int(w.size(1)), w.data_ptr<uint8_t>(), sp, pp, glu, split));
  return int(g_lin.size()) - 1;
}
void release(int h) { gemm_free(g_lin.at(h)); }
std::vector<int64_t> info(int h) {
  const auto& L = g_lin.at(h);
  return {L.fmt, L.n, L.k, L.npad, L.split, L.glu};
}
std::string path(int kind, int h, int M, int epi) { return gemm_path(kind, g_lin.at(h), M, epi); }

// fmt kGemmFp8b: (q, qs fp32 [M, k/128]); kGemmMxfp8A8: (q, qs uint8 [M, k/32])
std::vector<torch::Tensor> act_quant(torch::Tensor x, int fmt) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
  x = x.contiguous();
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = fmt == kGemmFp8b ? torch::empty({M, k / 128}, x.options().dtype(torch::kFloat32))
                             : torch::empty({M, k / 32}, x.options().dtype(torch::kUInt8));
  gemm_act_quant(fmt, reinterpret_cast<const bf16*>(x.data_ptr()), k, M, k, q.data_ptr<uint8_t>(), k, qs.data_ptr(),
                 cur());
  return {q, qs};
}

struct Call {
  std::vector<GemmOut> outs;
  std::vector<torch::Tensor> keep;  // outputs: y per weight; kEpiGluQ: q, qs
  GemmAct a;
};
// outputs per weight: kEpiF32 fp32 [M, n]; kEpiBf16 / kEpiAdd bf16 [M, n]; kEpiGlu bf16 [M, n/2]; kEpiGluQ q, qs
Call build(const std::vector<int64_t>& hs, const std::vector<int64_t>& epis, torch::Tensor x,
           c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs, c10::optional<torch::Tensor> e, int M,
           const std::vector<GemmLin>* lins = nullptr) {
  Call c;
  auto opt = x.options();
  for (size_t i = 0; i < hs.size(); i++) {
    const GemmLin& L = lins ? (*lins)[i] : g_lin.at(hs[i]);
    GemmOut o;
    o.L = &L, o.epi = int(epis[i]);
    if (o.epi == kEpiGluQ) {
      auto tq = torch::empty({M, L.n / 2}, opt.dtype(torch::kUInt8));
      auto ts = L.fmt == kGemmFp8b ? torch::empty({M, L.n / 256}, opt.dtype(torch::kFloat32))
                                   : torch::empty({M, L.n / 64}, opt.dtype(torch::kUInt8));
      o.q = tq.data_ptr<uint8_t>(), o.qs = ts.data_ptr(), o.ldq = L.n / 2;
      c.keep.push_back(tq), c.keep.push_back(ts);
    } else {
      const int64_t w = o.epi == kEpiGlu ? L.n / 2 : L.n;
      auto ty = torch::empty({M, w}, opt.dtype(o.epi == kEpiF32 ? torch::kFloat32 : torch::kBFloat16));
      o.y = ty.data_ptr(), o.ldy = int(w);
      c.keep.push_back(ty);
      if (o.epi == kEpiAdd) {
        TORCH_CHECK(e.has_value());
        o.e = reinterpret_cast<const bf16*>(e->data_ptr()), o.lde = int(e->size(1));
      }
    }
    c.outs.push_back(o);
  }
  c.a.x = reinterpret_cast<const bf16*>(x.data_ptr()), c.a.ldx = int(x.size(1));
  if (q.has_value()) {
    c.a.q = q->data_ptr<uint8_t>(), c.a.qs = qs->data_ptr(), c.a.ldq = int(q->size(1));
  }
  return c;
}

std::vector<torch::Tensor> run(int kind, std::vector<int64_t> hs, std::vector<int64_t> epis, torch::Tensor x, int M,
                               c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs,
                               c10::optional<torch::Tensor> e, bool chain) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  Call c = build(hs, epis, x, q, qs, e, M);
  gemm(kind, c.outs.data(), int(c.outs.size()), c.a, M, ws(), cur(), chain);
  return c.keep;
}

// ms per call: `iters` back-to-back calls between two events (the calls chain as in a step: each waits at
// griddepcontrol.wait, the next one's weights stream under its tail); cold: weight copies rotated (≥ 256 MB)
double bench(int kind, std::vector<int64_t> hs, std::vector<int64_t> epis, torch::Tensor x, int M, int iters, bool cold) {
  auto st = cur();
  size_t bytes = 0;
  for (auto h : hs) bytes += size_t(g_lin.at(h).npad) * g_lin.at(h).k;
  const int nc = cold ? int(std::min<size_t>(64, std::max<size_t>(1, (256u << 20) / bytes + 1))) : 1;
  std::vector<std::vector<GemmLin>> cp(nc);
  for (int c = 0; c < nc; c++)
    for (auto h : hs) {
      GemmLin L = g_lin.at(h);
      if (c > 0) {
        const GemmLin& o = g_lin.at(h);
        const size_t wb = size_t(o.npad / 16) * (o.k / 32) * 512;
        const size_t sb = o.fmt != kGemmFp8b ? size_t(o.npad / 16) * (o.k / 32) * 16 : size_t(o.npad / 16) * (o.k / 128) * 4;
        C10_CUDA_CHECK(cudaMalloc(&L.w, wb));
        C10_CUDA_CHECK(cudaMalloc(&L.s, sb));
        C10_CUDA_CHECK(cudaMemcpy(L.w, o.w, wb, cudaMemcpyDeviceToDevice));
        C10_CUDA_CHECK(cudaMemcpy(L.s, o.s, sb, cudaMemcpyDeviceToDevice));
      }
      cp[c].push_back(L);
    }
  std::vector<Call> calls;
  for (int c = 0; c < nc; c++) calls.push_back(build(hs, epis, x, c10::nullopt, c10::nullopt, c10::nullopt, M, &cp[c]));
  auto one = [&](int i) {
    Call& c = calls[i % nc];
    gemm(kind, c.outs.data(), int(c.outs.size()), c.a, M, ws(), st);
  };
  for (int i = 0; i < std::max(nc, 3); i++) one(i);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one(i + 1);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  for (int c = 1; c < nc; c++)
    for (auto& L : cp[c]) cudaFree(L.w), cudaFree(L.s);
  return ms / iters;
}
// ms per gemm_act_quant call (x bf16 [M, k] → q, qs), back to back
double bench_aq(torch::Tensor x, int fmt, int iters) {
  auto st = cur();
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M, k / 32}, x.options().dtype(torch::kUInt8));
  auto one = [&] {
    gemm_act_quant(fmt, reinterpret_cast<const bf16*>(x.data_ptr()), k, M, k, q.data_ptr<uint8_t>(), k, qs.data_ptr(), st);
  };
  for (int i = 0; i < 3; i++) one();
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one();
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("release", &release);
  m.def("info", &info);
  m.def("path", &path);
  m.def("act_quant", &act_quant);
  m.def("run", &run, py::arg("kind"), py::arg("hs"), py::arg("epis"), py::arg("x"), py::arg("M"),
        py::arg("q") = py::none(), py::arg("qs") = py::none(), py::arg("e") = py::none(), py::arg("chain") = false);
  m.def("bench", &bench);
  m.def("bench_aq", &bench_aq);
  m.def("test_pf_cfg", &gemm_test_pf_cfg);
  m.def("set_patch", [](const std::string& name, bool on) { glm53f::patch::set(name, on); });
  m.def("patch_on", [](const std::string& name) { return glm53f::patch::on(name); });
}
