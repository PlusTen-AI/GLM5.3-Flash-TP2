// Test binding for the KDA core (engine/src/kernels/kda/kda.cu): weights from torch tensors, state blobs and records
// as uint8 tensors [slots, bytes], one call per entry point, and timing (CUDA graph of back-to-back calls).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cmath>
#include <vector>

#include "core/log.h"
#include "kernels/kda/kda.h"
#include "model/patches.h"

namespace {
using glm53f::bf16;
glm53f::KdaW W;
torch::Tensor w_conv, w_expA, w_dt, w_norm;  // owners of W's arrays

// device arrays for one call (graph-free tests: refilled per call)
struct Ptrs {
  glm53f::KdaState* st = nullptr;
  glm53f::KdaState** sp = nullptr;
  glm53f::KdaRec* rc = nullptr;
  glm53f::KdaRec** rp = nullptr;
  glm53f::KdaRec* pc = nullptr;
  glm53f::KdaRec** pp = nullptr;
  int* seq = nullptr;
  int* np = nullptr;
  void** blob = nullptr;
  void** blob2 = nullptr;
  int cap = 0;
  void ensure(int n) {
    if (n <= cap) return;
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(st), cudaFree(sp), cudaFree(rc), cudaFree(rp), cudaFree(pc), cudaFree(pp), cudaFree(seq), cudaFree(np);
    cudaFree(blob), cudaFree(blob2);
    cap = std::max(n, 64);
    CUDA_CHECK(cudaMalloc(&st, cap * sizeof(glm53f::KdaState)));
    CUDA_CHECK(cudaMalloc(&sp, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&rc, cap * sizeof(glm53f::KdaRec)));
    CUDA_CHECK(cudaMalloc(&rp, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&pc, cap * sizeof(glm53f::KdaRec)));
    CUDA_CHECK(cudaMalloc(&pp, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&seq, (cap + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&np, cap * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&blob, cap * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&blob2, cap * sizeof(void*)));
  }
} D;

uint8_t* row(const torch::Tensor& t, int i, int64_t bytes) {
  TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kUInt8 && t.is_contiguous() && t.size(1) == bytes, "blob tensor");
  TORCH_CHECK(i >= 0 && i < t.size(0), "slot ", i);
  return t.data_ptr<uint8_t>() + size_t(i) * bytes;
}
int64_t sbytes() { return int64_t(glm53f::kda_state_bytes()); }
int64_t rbytes() { return int64_t(glm53f::kda_rec_bytes()); }

void put_states(const torch::Tensor& blobs, const std::vector<int>& idx, glm53f::KdaState* dst,
                glm53f::KdaState** ptrs, cudaStream_t s) {
  const int n = int(idx.size());
  std::vector<glm53f::KdaState> h(n);
  std::vector<glm53f::KdaState*> p(n);
  for (int i = 0; i < n; i++) h[i] = glm53f::kda_state_at(row(blobs, idx[i], sbytes())), p[i] = dst + i;
  CUDA_CHECK(cudaMemcpyAsync(dst, h.data(), n * sizeof(h[0]), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(ptrs, p.data(), n * sizeof(void*), cudaMemcpyHostToDevice, s));
}
void put_recs(const torch::Tensor& rec, const std::vector<int>& idx, glm53f::KdaRec* dst, glm53f::KdaRec** ptrs,
              cudaStream_t s) {
  const int n = int(idx.size());
  std::vector<glm53f::KdaRec> h(n);
  std::vector<glm53f::KdaRec*> p(n);
  for (int i = 0; i < n; i++) h[i] = glm53f::kda_rec_at(row(rec, idx[i], rbytes())), p[i] = dst + i;
  CUDA_CHECK(cudaMemcpyAsync(dst, h.data(), n * sizeof(h[0]), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(ptrs, p.data(), n * sizeof(void*), cudaMemcpyHostToDevice, s));
}
glm53f::KdaIn make_in(const torch::Tensor& qkv, const torch::Tensor& beta, const torch::Tensor& g,
                      const torch::Tensor& z) {
  for (const auto* t : {&qkv, &beta, &g, &z})
    TORCH_CHECK(t->is_cuda() && t->dtype() == torch::kBFloat16 && t->stride(1) == 1, "bf16 row-major input");
  auto P = [](const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr()); };
  glm53f::KdaIn in;
  in.qkv = P(qkv), in.ld_qkv = qkv.stride(0);
  in.beta = P(beta), in.ld_beta = beta.stride(0);
  in.g = P(g), in.ld_g = g.stride(0);
  in.z = P(z), in.ld_z = z.stride(0);
  return in;
}
bf16* B16(const torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }

// conv_w [12288,4] f32, A_log [32] f32, dt_bias [4096] f32, norm_w [128] bf16 (device); exp(A_log) on the host like
// kda_upload
void set_weights(torch::Tensor conv_w, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor norm_w) {
  w_conv = conv_w.contiguous(), w_dt = dt_bias.contiguous(), w_norm = norm_w.contiguous();
  auto al = A_log.to(torch::kCPU).contiguous();
  auto ea = torch::empty_like(al);
  for (int i = 0; i < al.numel(); i++) ea.data_ptr<float>()[i] = std::exp(al.data_ptr<float>()[i]);
  w_expA = ea.to(conv_w.device());
  W.conv_w = w_conv.data_ptr<float>(), W.expA = w_expA.data_ptr<float>(), W.dt_bias = w_dt.data_ptr<float>();
  W.norm_w = reinterpret_cast<const bf16*>(w_norm.data_ptr());
}

// kind 0 dec, 1 prefill; blobs [N, state_bytes] uint8; sequence b uses slot slots[b]; seq_start host [B+1]
void run(int kind, torch::Tensor qkv, torch::Tensor beta, torch::Tensor g, torch::Tensor z, torch::Tensor blobs,
         std::vector<int> slots, std::vector<int> seq_start, torch::Tensor core, c10::optional<torch::Tensor> o) {
  const int B = int(slots.size()), M = int(qkv.size(0));
  TORCH_CHECK(seq_start.size() == size_t(B + 1) && seq_start[B] == M && core.is_contiguous(), "seq_start / core");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(B + 1);
  put_states(blobs, slots, D.st, D.sp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.seq, seq_start.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice, s));
  glm53f::kda_forward(kind ? glm53f::KdaKind::prefill : glm53f::KdaKind::dec, W, make_in(qkv, beta, g, z), B16(core),
                      D.sp, D.seq, B, M, s, o ? B16(*o) : nullptr);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// kda_verify: sequence b uses state slot slots[b], writes record row new_idx[b], first applies npend[b] rows of record
// row pend_idx[b]
void verify(torch::Tensor qkv, torch::Tensor beta, torch::Tensor g, torch::Tensor z, torch::Tensor blobs,
            torch::Tensor rec, std::vector<int> slots, std::vector<int> new_idx, std::vector<int> pend_idx,
            std::vector<int> npend, std::vector<int> seq_start, torch::Tensor core) {
  const int B = int(slots.size()), M = int(qkv.size(0));
  TORCH_CHECK(seq_start.size() == size_t(B + 1) && seq_start[B] == M && new_idx.size() == size_t(B) &&
              pend_idx.size() == size_t(B) && npend.size() == size_t(B), "seq_start / idx");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(B + 1);
  put_states(blobs, slots, D.st, D.sp, s);
  put_recs(rec, new_idx, D.rc, D.rp, s);
  put_recs(rec, pend_idx, D.pc, D.pp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.seq, seq_start.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(D.np, npend.data(), B * sizeof(int), cudaMemcpyHostToDevice, s));
  glm53f::kda_verify(W, make_in(qkv, beta, g, z), B16(core), D.sp, D.rp, D.pp, D.np, D.seq, B, M, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// kda_commit over L·B pairs: pair p uses state slot st_idx[p], record row rec_idx[p], n[p % B] rows
void commit(torch::Tensor blobs, torch::Tensor rec, std::vector<int> st_idx, std::vector<int> rec_idx,
            std::vector<int> n) {
  const int B = int(n.size()), P = int(st_idx.size());
  TORCH_CHECK(B > 0 && P % B == 0 && rec_idx.size() == size_t(P), "commit");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(P);
  put_states(blobs, st_idx, D.st, D.sp, s);
  put_recs(rec, rec_idx, D.rc, D.rp, s);
  CUDA_CHECK(cudaMemcpyAsync(D.np, n.data(), B * sizeof(int), cudaMemcpyHostToDevice, s));
  glm53f::kda_commit(D.sp, D.rp, D.np, P / B, B, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// dst rows dst_idx[i] ← src rows src_idx[i] (whole blobs)
void copy_states(torch::Tensor dst, std::vector<int> dst_idx, torch::Tensor src, std::vector<int> src_idx) {
  const int n = int(dst_idx.size());
  TORCH_CHECK(src_idx.size() == size_t(n), "copy");
  auto s = at::cuda::getCurrentCUDAStream().stream();
  D.ensure(n);
  std::vector<void*> d(n), r(n);
  for (int i = 0; i < n; i++) d[i] = row(dst, dst_idx[i], sbytes()), r[i] = row(src, src_idx[i], sbytes());
  CUDA_CHECK(cudaMemcpyAsync(D.blob, d.data(), n * sizeof(void*), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(D.blob2, r.data(), n * sizeof(void*), cudaMemcpyHostToDevice, s));
  glm53f::kda_copy_states(D.blob, const_cast<const void* const*>(D.blob2), n, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// µs per call, `iters` calls replayed as one CUDA graph (after one warm replay), cycling `sets` state sets so the
// states come from DRAM. kind 0 dec: B sequences × T rows; pend < 0 → kda_forward(dec), pend ≥ 0 → kda_verify with
// pend pending rows (double-buffered records); kind 1 prefill: B sequences × T rows.
double bench(int kind, int B, int T, int pend, int sets, int iters) {
  const int M = B * T, NS = sets * B, NR = 2 * NS;
  auto o = torch::TensorOptions().device(torch::kCUDA);
  auto qkv = (torch::randn({M, glm53f::kKdaQKV}, o) * 0.5).to(torch::kBFloat16);
  auto beta = torch::randn({M, glm53f::kKdaH}, o).to(torch::kBFloat16);
  auto g = torch::randn({M, glm53f::kKdaP}, o).to(torch::kBFloat16);
  auto z = torch::randn({M, glm53f::kKdaP}, o).to(torch::kBFloat16);
  auto core = torch::empty({M, glm53f::kKdaP}, o.dtype(torch::kBFloat16));
  auto blobs = torch::zeros({NS, sbytes()}, o.dtype(torch::kUInt8));
  auto rec = torch::empty({kind == 0 && pend >= 0 ? NR : 1, rbytes()}, o.dtype(torch::kUInt8));
  rec.view(torch::kFloat32).normal_(0.f, 0.01f);
  glm53f::KdaState *st = nullptr, **sp = nullptr;
  glm53f::KdaRec *rc = nullptr, **rp = nullptr;
  int *seq = nullptr, *np = nullptr;
  CUDA_CHECK(cudaMalloc(&st, NS * sizeof(*st)));
  CUDA_CHECK(cudaMalloc(&sp, NS * sizeof(void*)));
  CUDA_CHECK(cudaMalloc(&rc, NR * sizeof(*rc)));
  CUDA_CHECK(cudaMalloc(&rp, NR * sizeof(void*)));
  CUDA_CHECK(cudaMalloc(&seq, (B + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&np, B * sizeof(int)));
  std::vector<glm53f::KdaState> hs(NS);
  std::vector<glm53f::KdaState*> hsp(NS);
  std::vector<glm53f::KdaRec> hr(NR);
  std::vector<glm53f::KdaRec*> hrp(NR);
  for (int k = 0; k < NS; k++) hs[k] = glm53f::kda_state_at(row(blobs, k, sbytes())), hsp[k] = st + k;
  for (int k = 0; k < NR; k++) {
    if (rec.size(0) == NR) hr[k] = glm53f::kda_rec_at(row(rec, k, rbytes()));
    hrp[k] = rc + k;
  }
  std::vector<int> hq(B + 1), hn(B, std::max(pend, 0));
  for (int b = 0; b <= B; b++) hq[b] = b * T;
  CUDA_CHECK(cudaMemcpy(st, hs.data(), NS * sizeof(*st), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(sp, hsp.data(), NS * sizeof(void*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rc, hr.data(), NR * sizeof(*rc), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rp, hrp.data(), NR * sizeof(void*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(seq, hq.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(np, hn.data(), B * sizeof(int), cudaMemcpyHostToDevice));
  const auto in = make_in(qkv, beta, g, z);
  cudaStream_t cs;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
  auto call = [&](int k) {
    const size_t at = size_t(k % sets) * B;
    if (kind == 1) glm53f::kda_forward(glm53f::KdaKind::prefill, W, in, B16(core), sp + at, seq, B, M, cs);
    else if (pend < 0) glm53f::kda_forward(glm53f::KdaKind::dec, W, in, B16(core), sp + at, seq, B, M, cs);
    else  // record parity alternates per pass over the sets
      glm53f::kda_verify(W, in, B16(core), sp + at, rp + ((k / sets) & 1) * NS + at,
                         rp + (((k / sets) & 1) ^ 1) * NS + at, np, seq, B, M, cs);
  };
  for (int k = 0; k < sets; k++) call(k);  // first launches (smem attributes) outside the capture
  CUDA_CHECK(cudaStreamSynchronize(cs));
  cudaGraph_t gr;
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
  for (int k = 0; k < iters; k++) call(k);
  CUDA_CHECK(cudaStreamEndCapture(cs, &gr));
  CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
  CUDA_CHECK(cudaGraphLaunch(ge, cs));  // warm
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  cudaEventRecord(e0, cs);
  CUDA_CHECK(cudaGraphLaunch(ge, cs));
  cudaEventRecord(e1, cs);
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  cudaGraphExecDestroy(ge), cudaGraphDestroy(gr), cudaStreamDestroy(cs);
  cudaFree(st), cudaFree(sp), cudaFree(rc), cudaFree(rp), cudaFree(seq), cudaFree(np);
  return 1000.0 * ms / iters;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("state_bytes", &sbytes);
  m.def("rec_bytes", &rbytes);
  m.def("set_weights", &set_weights);
  m.def("run", &run, py::arg("kind"), py::arg("qkv"), py::arg("beta"), py::arg("g"), py::arg("z"), py::arg("blobs"),
        py::arg("slots"), py::arg("seq_start"), py::arg("core"), py::arg("o") = py::none());
  m.def("verify", &verify);
  m.def("commit", &commit);
  m.def("copy_states", &copy_states);
  m.def("bench", &bench);
  m.def("set_patch", [](const std::string& n, bool on) { glm53f::patch::set(n, on); });
}
