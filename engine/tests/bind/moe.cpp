// Test binding for the MoE family (engine/src/kernels/moe/): synthetic or real experts packed from checkpoint-layout
// tensors, forward per step kind, routing outputs, logits, and per-call timing (events, L2 flushed between calls).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <limits>
#include <map>
#include <vector>

#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace mo = glm53f::moe;
namespace {
std::map<int, mo::MoeW*> Ws;
std::map<int, mo::MoeScratch*> Ss;
int next_h = 1;
cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }
const uint8_t* u8(const torch::Tensor& t) { return t.data_ptr<uint8_t>(); }
void chk(const torch::Tensor& t, at::ScalarType dt, std::vector<int64_t> shape) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.sizes().vec() == shape, "bad tensor");
}

int alloc(int fmt) {
  Ws[next_h] = mo::moe_alloc(mo::Fmt(fmt));
  return next_h++;
}
void free_(int h) {
  cudaDeviceSynchronize();
  mo::moe_free(Ws.at(h));
  Ws.erase(h);
}
// gate/up [E,1024,2048] u8, their scales [E,1024,256] u8 (e4m3), down [E,4096,512], down scales [E,4096,64],
// globals [E,3] fp32 (gate, up, down) on the host; router [288,4096] bf16, bias [288] fp32
void pack(int h, torch::Tensor gate, torch::Tensor gate_s, torch::Tensor up, torch::Tensor up_s, torch::Tensor down,
          torch::Tensor down_s, torch::Tensor glob, torch::Tensor router, torch::Tensor bias) {
  const int E = mo::kE;
  chk(gate, torch::kUInt8, {E, mo::kI, mo::kH / 2});
  chk(up, torch::kUInt8, {E, mo::kI, mo::kH / 2});
  chk(gate_s, torch::kUInt8, {E, mo::kI, mo::kH / 16});
  chk(up_s, torch::kUInt8, {E, mo::kI, mo::kH / 16});
  chk(down, torch::kUInt8, {E, mo::kH, mo::kI / 2});
  chk(down_s, torch::kUInt8, {E, mo::kH, mo::kI / 16});
  chk(router, torch::kBFloat16, {E, mo::kH});
  chk(bias, torch::kFloat32, {E});
  auto g = glob.to(torch::kCPU).contiguous();
  const float* gp = g.data_ptr<float>();
  for (int e = 0; e < E; e++) {
    mo::ExpertSrc s{};
    s.gate = u8(gate) + size_t(e) * mo::kI * (mo::kH / 2);
    s.up = u8(up) + size_t(e) * mo::kI * (mo::kH / 2);
    s.gate_s = u8(gate_s) + size_t(e) * mo::kI * (mo::kH / 16);
    s.up_s = u8(up_s) + size_t(e) * mo::kI * (mo::kH / 16);
    s.down = u8(down) + size_t(e) * mo::kH * (mo::kI / 2);
    s.down_s = u8(down_s) + size_t(e) * mo::kH * (mo::kI / 16);
    s.ld_gate = s.ld_up = mo::kH / 2;
    s.ld_gate_s = s.ld_up_s = mo::kH / 16;
    s.ld_down = mo::kI / 2;
    s.ld_down_s = mo::kI / 16;
    s.g_gate = gp[3 * e];
    s.g_up = gp[3 * e + 1];
    s.g_down = gp[3 * e + 2];
    mo::moe_pack_expert(Ws.at(h), e, s, cur());
  }
  mo::moe_set_router(Ws.at(h), reinterpret_cast<const glm53f::bf16*>(router.data_ptr()), bias.data_ptr<float>(), cur());
}

// the checkpoint's input_scale per expert: gate_up [288, 2], down [288] fp32 (any device)
void set_input_scales(int h, torch::Tensor gate_up, torch::Tensor down) {
  auto gu = gate_up.to(torch::kCPU, torch::kFloat32).contiguous(), dn = down.to(torch::kCPU, torch::kFloat32).contiguous();
  TORCH_CHECK(gu.numel() == 2 * mo::kE && dn.numel() == mo::kE);
  mo::moe_set_input_scales(Ws.at(h), gu.data_ptr<float>(), dn.data_ptr<float>(), cur());
}
// the NVFP4 activation rows of the last kW4A4 call: (codes [M, 2048], scales [M, 256]) uint8
std::vector<torch::Tensor> last_xq(int sh, int M) {
  const uint8_t *q, *sc;
  mo::moe_last_xq(Ss.at(sh), &q, &sc);
  auto o = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  auto tq = torch::empty({M, mo::kH / 2}, o), ts = torch::empty({M, mo::kH / 16}, o);
  cudaMemcpyAsync(tq.data_ptr(), q, size_t(M) * (mo::kH / 2), cudaMemcpyDeviceToDevice, cur());
  cudaMemcpyAsync(ts.data_ptr(), sc, size_t(M) * (mo::kH / 16), cudaMemcpyDeviceToDevice, cur());
  return {tq, ts};
}
int scratch(int max_pf) {
  Ss[next_h] = mo::moe_scratch(max_pf, cur());
  return next_h++;
}
void scratch_free(int h) {
  cudaDeviceSynchronize();
  mo::moe_scratch_free(Ss.at(h));
  Ss.erase(h);
}

// x [M,4096] bf16 → (out [M,4096], ids [M,8], w [M,8]); shared: optional [M,4096] bf16; poison: out (NaN) and the
// prefill h scratch (0xFF) filled before the call (an element the call does not write fails a comparison)
std::vector<torch::Tensor> forward(int h, int sh, int kind, torch::Tensor x, c10::optional<torch::Tensor> shared,
                                   bool poison) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(1) == mo::kH && x.is_contiguous());
  const int M = x.size(0);
  auto out = poison ? torch::full_like(x, std::numeric_limits<float>::quiet_NaN()) : torch::empty_like(x);
  if (poison) mo::moe_poison(Ss.at(sh), cur());
  auto ids = torch::empty({M, mo::kTopK}, x.options().dtype(torch::kInt32));
  auto w = torch::empty({M, mo::kTopK}, x.options().dtype(torch::kFloat32));
  const glm53f::bf16* sp = nullptr;
  if (shared) {
    TORCH_CHECK(shared->sizes() == x.sizes() && shared->is_contiguous() && shared->scalar_type() == torch::kBFloat16);
    sp = reinterpret_cast<const glm53f::bf16*>(shared->data_ptr());
  }
  // P2609: the launch in two (routing, experts); kind kDecA16 (P4004) too, M ≤ 128
  const bool a16 = kind == mo::kDecA16;
  if ((kind == mo::kDec || (a16 && M <= mo::kDecMax)) && glm53f::patch::on("moe_route_first")) {
    mo::moe_route(Ws.at(h), Ss.at(sh), reinterpret_cast<const glm53f::bf16*>(x.data_ptr()), mo::kH, M,
                  ids.data_ptr<int>(), w.data_ptr<float>(), cur(), a16);
    mo::moe_experts(Ws.at(h), Ss.at(sh), M, reinterpret_cast<glm53f::bf16*>(out.data_ptr()), mo::kH, sp, cur(), a16);
    return {out, ids, w};
  }
  mo::moe_forward(Ws.at(h), Ss.at(sh), mo::Kind(kind), reinterpret_cast<const glm53f::bf16*>(x.data_ptr()), mo::kH, M,
                  reinterpret_cast<glm53f::bf16*>(out.data_ptr()), mo::kH, sp, ids.data_ptr<int>(), w.data_ptr<float>(),
                  cur());
  return {out, ids, w};
}
torch::Tensor logits(int sh, int M) {
  auto t = torch::empty({M, mo::kE}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
  cudaMemcpyAsync(t.data_ptr(), mo::moe_last_logits(Ss.at(sh)), size_t(M) * mo::kE * 4, cudaMemcpyDeviceToDevice, cur());
  return t;
}
int distinct(int sh) { return mo::moe_last_distinct(Ss.at(sh), cur()); }
std::vector<double> pf_prof(int h, int sh, torch::Tensor x) {
  auto out = torch::empty_like(x);
  float ms[4];
  mo::moe_prefill_prof(Ws.at(h), Ss.at(sh), reinterpret_cast<const glm53f::bf16*>(x.data_ptr()), x.size(0),
                       reinterpret_cast<glm53f::bf16*>(out.data_ptr()), ms, cur());
  return {ms[0], ms[1], ms[2], ms[3]};
}
std::vector<double> phases(int sh) {
  double us[7];
  mo::moe_last_phases(Ss.at(sh), us, cur());
  return std::vector<double>(us, us + 7);
}
void set_patch(const std::string& name, bool on) { glm53f::patch::set(name, on); }
bool patch_on(const std::string& name) { return glm53f::patch::on(name); }
std::vector<double> bytes(int h) {  // (device bytes of the experts, P1200 escape-pool blocks)
  unsigned esc = 0;
  const size_t b = mo::moe_bytes(Ws.at(h), &esc);
  return {double(b), double(esc)};
}

// median ms of `iters` calls, each timed alone with events, a 96 MB write between calls (L2 flushed)
double time_ms(int h, int sh, int kind, torch::Tensor x, int iters) {
  const int M = x.size(0);
  auto out = torch::empty_like(x);
  auto flush = torch::empty({96 << 20}, x.options().dtype(torch::kUInt8));
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  std::vector<float> ms;
  for (int i = 0; i < iters + 1; i++) {
    cudaMemsetAsync(flush.data_ptr(), i & 255, flush.numel(), cur());
    cudaEventRecord(a, cur());
    const bool a16 = kind == mo::kDecA16;
    if ((kind == mo::kDec || (a16 && M <= mo::kDecMax)) && glm53f::patch::on("moe_route_first")) {
      mo::moe_route(Ws.at(h), Ss.at(sh), reinterpret_cast<const glm53f::bf16*>(x.data_ptr()), mo::kH, M, nullptr,
                    nullptr, cur(), a16);
      mo::moe_experts(Ws.at(h), Ss.at(sh), M, reinterpret_cast<glm53f::bf16*>(out.data_ptr()), mo::kH, nullptr, cur(),
                      a16);
    } else {
      mo::moe_forward(Ws.at(h), Ss.at(sh), mo::Kind(kind), reinterpret_cast<const glm53f::bf16*>(x.data_ptr()), mo::kH,
                      M, reinterpret_cast<glm53f::bf16*>(out.data_ptr()), mo::kH, nullptr, nullptr, nullptr, cur());
    }
    cudaEventRecord(b, cur());
    cudaEventSynchronize(b);
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    if (i) ms.push_back(t);  // first call warms up
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}
torch::Tensor probe_a4(torch::Tensor regs) {  // int32 [32, 8] cuda → fp32 [32, 4]
  TORCH_CHECK(regs.is_cuda() && regs.is_contiguous() && regs.numel() == 256 && regs.scalar_type() == torch::kInt32);
  auto d = torch::empty({32, 4}, regs.options().dtype(torch::kFloat32));
  mo::moe_probe_a4(reinterpret_cast<const uint32_t*>(regs.data_ptr()), d.data_ptr<float>(), cur());
  return d;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc", &alloc);
  m.def("free", &free_);
  m.def("pack", &pack);
  m.def("set_input_scales", &set_input_scales);
  m.def("last_xq", &last_xq);
  m.def("scratch", &scratch);
  m.def("scratch_free", &scratch_free);
  m.def("forward", &forward, py::arg("h"), py::arg("sh"), py::arg("kind"), py::arg("x"), py::arg("shared") = py::none(),
        py::arg("poison") = false);
  m.def("logits", &logits);
  m.def("distinct", &distinct);
  m.def("phases", &phases);
  m.def("pf_prof", &pf_prof);
  m.def("probe_a4", &probe_a4);
  m.def("set_patch", &set_patch);
  m.def("patch_on", &patch_on);
  m.def("bytes", &bytes);
  m.def("time_ms", &time_ms);
}
