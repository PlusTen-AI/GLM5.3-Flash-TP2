// Test binding (vision_test: model/vision.cc would clash with a vision.o) for the vision tower (engine/src/model/vision.{h,cc}, kernels/vision): the tower on rank 0's weights,
// an encode (patch bytes + grids → embeddings), the intermediates, ms per encode
// (CUDA events).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstring>
#include <memory>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/vision/vision.h"
#include "model/vision.h"

namespace {
using namespace glm53f;
std::unique_ptr<Weights> g_w;
std::unique_ptr<Vision> g_v;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

std::vector<VisGrid> grids_of(const std::vector<std::vector<int64_t>>& g) {
  std::vector<VisGrid> v;
  for (auto& x : g) {
    TORCH_CHECK(x.size() == 3, "grid (t, h, w)");
    v.push_back(VisGrid{int(x[0]), int(x[1]), int(x[2])});
  }
  return v;
}

double init(const std::string& model, const std::string& table, int max_patches, int stage_rows, int mlp_rows) {
  g_v.reset(), g_w.reset();
  g_w = std::make_unique<Weights>(model, table, 0);
  VisionCfg c;
  c.max_patches = max_patches, c.stage_rows = stage_rows, c.mlp_rows = mlp_rows;
  g_v = std::make_unique<Vision>(*g_w, cur(), c);
  TORCH_CHECK(g_v->on(), "rank 0 holds no vision tower (table rule?)");
  return double(g_v->bytes()) / double(1 << 30);
}
void release() { g_v.reset(), g_w.reset(); }

torch::Tensor encode(torch::Tensor patches, const std::vector<std::vector<int64_t>>& g, bool taps) {
  TORCH_CHECK(patches.device().is_cpu() && patches.dtype() == torch::kUInt8 && patches.dim() == 2 &&
              patches.size(1) == vis::kPatch);
  patches = patches.contiguous();
  g_v->set_taps(taps);
  g_v->encode(patches.data_ptr<uint8_t>(), grids_of(g));
  auto out = torch::empty({g_v->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), g_v->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  return out;
}

std::vector<std::tuple<std::string, torch::Tensor>> taps() {
  std::vector<std::tuple<std::string, torch::Tensor>> v;
  for (auto& [n, p] : g_v->taps()) {
    auto t = torch::empty({p.second[0], p.second[1]}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), p.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    v.push_back({n, t});
  }
  return v;
}

// ms per encode: `reps` back-to-back calls timed with events (the host part — positions, tiles, the patch upload — in)
double time_encode(torch::Tensor patches, const std::vector<std::vector<int64_t>>& g, int reps) {
  patches = patches.contiguous();
  auto gr = grids_of(g);
  g_v->set_taps(false);
  g_v->encode(patches.data_ptr<uint8_t>(), gr);  // warm
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a, cur()));
  for (int i = 0; i < reps; i++) g_v->encode(patches.data_ptr<uint8_t>(), gr);
  CUDA_CHECK(cudaEventRecord(b, cur()));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a), cudaEventDestroy(b);
  return ms / reps;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &release);
  m.def("encode", &encode);
  m.def("taps", &taps);
  m.def("time_encode", &time_encode);
}
