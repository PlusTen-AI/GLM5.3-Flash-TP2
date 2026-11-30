// Test binding for the mla family (engine/src/kernels/mla/mla.cu): the three ops and the cache store on torch tensors,
// on the current stream. Cache: kv [rows, 512] bf16; table [slots, ld] int32 page ids (or an empty tensor: contiguous,
// slot_rows rows a slot).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "kernels/mla/mla.h"

namespace {
using glm53f::bf16;

const bf16* cb(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr()); }
bf16* mb(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }

glm53f::MlaCache cache(torch::Tensor kv, torch::Tensor table, int page_shift, long slot_rows) {
  TORCH_CHECK(kv.dtype() == torch::kBFloat16 && kv.size(-1) == glm53f::kMlaLat && kv.is_contiguous(), "kv");
  glm53f::MlaCache c;
  c.kv = mb(kv);
  if (table.numel()) {
    TORCH_CHECK(table.dtype() == torch::kInt32 && table.dim() == 2 && table.is_contiguous(), "table");
    c.table = table.data_ptr<int>();
    c.ld_table = int(table.size(1));
    c.page_shift = page_shift;
  }
  c.slot_rows = slot_rows;
  return c;
}

void absorb(torch::Tensor q, torch::Tensor kvb, torch::Tensor q_lat, int kind) {
  const int M = int(q.size(0));
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) >= glm53f::kMlaHeads * glm53f::kMlaNope, "q");
  TORCH_CHECK(kvb.is_contiguous() && kvb.size(0) == glm53f::kMlaHeads * 512 && kvb.size(1) == 512, "kvb");
  TORCH_CHECK(q_lat.is_contiguous() && q_lat.numel() >= (long)M * glm53f::kMlaHeads * glm53f::kMlaLat, "q_lat");
  glm53f::mla_absorb(cb(q), q.stride(0), cb(kvb), M, mb(q_lat), glm53f::MlaKind(kind), cur());
}

void vup(torch::Tensor o_lat, torch::Tensor kvb, torch::Tensor o, int kind) {
  const int M = int(o_lat.size(0));
  TORCH_CHECK(o_lat.is_contiguous() && kvb.is_contiguous() && o.stride(1) == 1, "vup layout");
  glm53f::mla_vup(cb(o_lat), cb(kvb), M, mb(o), o.stride(0), glm53f::MlaKind(kind), cur());
}

long ws_bytes() { return long(glm53f::mla_ws_bytes()); }

// cnt / o_lat / o32: empty tensors to skip
void attn(torch::Tensor q_lat, torch::Tensor list, torch::Tensor cnt, torch::Tensor slot, torch::Tensor kv, torch::Tensor table,
          int page_shift, long slot_rows, torch::Tensor o_lat, torch::Tensor o32, torch::Tensor ws, int kind) {
  const int M = int(list.size(0));
  TORCH_CHECK(list.dtype() == torch::kInt32 && list.is_contiguous() && slot.dtype() == torch::kInt32, "list / slot");
  TORCH_CHECK(q_lat.is_contiguous() && q_lat.numel() >= (long)M * glm53f::kMlaHeads * glm53f::kMlaLat, "q_lat");
  TORCH_CHECK(ws.numel() == 0 || ws.nbytes() >= glm53f::mla_ws_bytes(), "ws");
  TORCH_CHECK(cnt.numel() == 0 || (cnt.dtype() == torch::kInt32 && cnt.numel() == M), "cnt");
  glm53f::mla_attn(cb(q_lat), list.data_ptr<int>(), int(list.size(1)), cnt.numel() ? cnt.data_ptr<int>() : nullptr,
                   slot.data_ptr<int>(), M,
                   cache(kv, table, page_shift, slot_rows), o_lat.numel() ? mb(o_lat) : nullptr,
                   o32.numel() ? o32.data_ptr<float>() : nullptr, ws.numel() ? ws.data_ptr() : nullptr,
                   glm53f::MlaKind(kind), cur());
}

void kv_store(torch::Tensor kvn, torch::Tensor slot, torch::Tensor pos, torch::Tensor kv, torch::Tensor table,
              int page_shift, long slot_rows) {
  glm53f::mla_kv_store(cb(kvn), kvn.stride(0), slot.data_ptr<int>(), pos.data_ptr<int>(), int(kvn.size(0)),
                       cache(kv, table, page_shift, slot_rows), cur());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("absorb", &absorb);
  m.def("vup", &vup);
  m.def("ws_bytes", &ws_bytes);
  m.def("attn", &attn);
  m.def("kv_store", &kv_store);
}
