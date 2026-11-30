// Test binding for the indexer family (engine/src/kernels/indexer/indexer.cu): every stage on caller-owned tensors
// (head weights, query rotation, LayerNorm + pooling + ring, scores, local selection, rank merge + expand) and the
// MMA probe (tests/test_indexer.py).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/indexer/indexer.h"

namespace {
using glm53f::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
T* P(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

const glm53f::IdxSeq* S(const torch::Tensor& s) {
  TORCH_CHECK(s.dtype() == torch::kInt32 && s.dim() == 2 && s.size(1) == 4 && s.is_contiguous() && s.is_cuda());
  return P<const glm53f::IdxSeq>(s);
}
// w: [weights_proj [32,4096], k_norm.weight [128], k_norm.bias [128], ape [4,128]] bf16
glm53f::IdxW W(const std::vector<torch::Tensor>& w) {
  TORCH_CHECK(w.size() == 4);
  for (auto& t : w) TORCH_CHECK(t.dtype() == torch::kBFloat16 && t.is_contiguous());
  glm53f::IdxW r;
  r.wp = P<const bf16>(w[0]), r.ln_w = P<const bf16>(w[1]), r.ln_b = P<const bf16>(w[2]), r.ape = P<const bf16>(w[3]);
  return r;
}
// pool uint8 [slots, pages, 8448], ring bf16 [slots, 16, 2, 128]
glm53f::IdxCache C(torch::Tensor pool, torch::Tensor ring, int rank, int nrank) {
  TORCH_CHECK(pool.dim() == 3 && pool.size(2) == glm53f::kIdxPage && pool.dtype() == torch::kUInt8);
  TORCH_CHECK(ring.dim() == 4 && ring.size(1) == glm53f::kIdxRing && ring.size(2) == 2 && ring.size(3) == 128);
  glm53f::IdxCache c;
  c.pool = P<uint8_t>(pool), c.ring = P<bf16>(ring), c.slot_pages = pool.size(1), c.rank = rank, c.nrank = nrank;
  return c;
}

torch::Tensor weights(torch::Tensor x, std::vector<torch::Tensor> w) {
  const int M = int(x.size(0));
  auto out = torch::empty({M, glm53f::kIdxHeads}, x.options().dtype(torch::kFloat32));
  glm53f::idx_weights(P<const bf16>(x), M, W(w), P<float>(out), st());
  return out;
}
std::vector<torch::Tensor> query(torch::Tensor q, torch::Tensor hw) {
  const int M = int(q.size(0));
  auto q8 = torch::empty({M, glm53f::kIdxHeads, 128}, q.options().dtype(torch::kUInt8));
  auto wq = torch::empty({M, glm53f::kIdxHeads}, q.options().dtype(torch::kFloat32));
  glm53f::idx_query(P<const bf16>(q), P<const float>(hw), M, P<uint8_t>(q8), P<float>(wq), st());
  return {q8, wq};
}
torch::Tensor knorm(torch::Tensor kraw, std::vector<torch::Tensor> w) {
  auto kn = torch::empty_like(kraw);
  glm53f::idx_knorm(P<const bf16>(kraw), int(kraw.size(0)), W(w), P<bf16>(kn), st());
  return kn;
}
void kpool(torch::Tensor kraw, torch::Tensor gate, torch::Tensor seqs, std::vector<torch::Tensor> w, torch::Tensor pl,
           torch::Tensor ring, int rank, int nrank) {
  glm53f::idx_kpool(P<const bf16>(kraw), P<const bf16>(gate), S(seqs), int(seqs.size(0)), int(kraw.size(0)), W(w),
                    C(pl, ring, rank, nrank), st());
}
torch::Tensor score(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int r0, int rows, int max_pos,
                    torch::Tensor pl, torch::Tensor ring, int rank, int nrank) {
  const int ldl = glm53f::idx_score_ld(max_pos, rank, nrank);
  auto L = torch::full({rows, ldl}, std::nan(""), wq.options());
  glm53f::idx_score(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), r0, rows, max_pos,
                    C(pl, ring, rank, nrank), P<float>(L), ldl, st());
  return L;
}
void score_into(torch::Tensor L, torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, torch::Tensor pl,
                torch::Tensor ring, int rank, int nrank) {
  glm53f::idx_score(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), 0, int(q8.size(0)), max_pos,
                    C(pl, ring, rank, nrank), P<float>(L), int(L.size(1)), st());
}
int64_t ws_bytes(int rows, int max_pos, int nrank, bool prefill) {
  return int64_t(glm53f::idx_ws_bytes(rows, max_pos, nrank, prefill));
}
// → cand int32 [M, 512, 2] (key as int32 bits, g)
torch::Tensor select_(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, bool prefill,
                     torch::Tensor pl, torch::Tensor ring, int rank, int nrank, torch::Tensor ws) {
  const int M = int(q8.size(0));
  auto cand = torch::empty({M, glm53f::kIdxList, 2}, q8.options().dtype(torch::kInt32));
  glm53f::idx_select(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), M, max_pos, prefill,
                     C(pl, ring, rank, nrank), P<glm53f::IdxCand>(cand), ws.data_ptr(), size_t(ws.numel()), st());
  return cand;
}
// cand int32 [nrank, M, 512, 2] → idx [M, kIdxLd], cnt [M]
std::vector<torch::Tensor> merge(torch::Tensor cand, torch::Tensor seqs) {
  TORCH_CHECK(cand.dim() == 4 && cand.size(2) == glm53f::kIdxList && cand.is_contiguous());
  const int nrank = int(cand.size(0)), M = int(cand.size(1));
  auto idx = torch::empty({M, glm53f::kIdxLd}, cand.options());
  auto cnt = torch::empty({M}, cand.options());
  glm53f::idx_merge(P<const glm53f::IdxCand>(cand), nrank, S(seqs), int(seqs.size(0)), M, P<int>(idx), P<int>(cnt),
                    st());
  return {idx, cnt};
}
void force_path(int path, int stride) { glm53f::idx_force_path(path, stride); }
torch::Tensor mma_probe(torch::Tensor q8, torch::Tensor k8) {
  const int n = int(q8.size(0));
  auto d = torch::empty({n, 3, 16, 8}, q8.options().dtype(torch::kFloat32));
  glm53f::idx_mma_probe(P<const uint8_t>(q8), P<const uint8_t>(k8), n, P<float>(d), st());
  return d;
}
std::vector<int64_t> perm() {  // byte position of each dim (MMA order)
  std::vector<int64_t> v(128);
  for (int d = 0; d < 128; d++) v[d] = glm53f::idx_pos_of(d);
  return v;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("weights", &weights);
  m.def("query", &query);
  m.def("knorm", &knorm);
  m.def("kpool", &kpool);
  m.def("score", &score);
  m.def("score_into", &score_into);
  m.def("ws_bytes", &ws_bytes);
  m.def("select", &select_);
  m.def("merge", &merge);
  m.def("force_path", &force_path);
  m.def("mma_probe", &mma_probe);
  m.def("perm", &perm);
}
