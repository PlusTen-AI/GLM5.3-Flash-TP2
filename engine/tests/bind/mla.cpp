// Test binding for the mla family (engine/src/kernels/mla/mla.cu): the ops, the merge and the cache store on torch
// tensors, on the current stream. Cache: kv [rows, 1024 | 528] uint8 (bf16 | fp8_ds_mla rows); table [slots, ld]
// int32 page ids (or an empty tensor: contiguous, slot_rows rows a slot); split 1 | 2 and rank (position split).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "kernels/mla/mla.h"
#include "model/patches.h"

namespace {
using glm53f::bf16;

const bf16* cb(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr()); }
bf16* mb(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }

glm53f::MlaCache cache(torch::Tensor kv, torch::Tensor table, int page_shift, long slot_rows, int split, int rank) {
  TORCH_CHECK(kv.dtype() == torch::kUInt8 && kv.dim() == 2 && kv.is_contiguous(), "kv: uint8 rows");
  TORCH_CHECK(kv.size(1) == glm53f::kMlaRowBf16 || kv.size(1) == glm53f::kMlaRowFp8, "kv row bytes");
  glm53f::MlaCache c;
  c.kv = kv.data_ptr();
  c.fp8 = kv.size(1) == glm53f::kMlaRowFp8;
  if (table.numel()) {
    TORCH_CHECK(table.dtype() == torch::kInt32 && table.dim() == 2 && table.is_contiguous(), "table");
    c.table = table.data_ptr<int>();
    c.ld_table = int(table.size(1));
    c.page_shift = page_shift;
  }
  c.slot_rows = slot_rows;
  c.split = split, c.rank = rank;
  return c;
}

void absorb(torch::Tensor q, torch::Tensor kvb, torch::Tensor q_lat, int kind) {
  const int M = int(q.size(0)), H = int(kvb.size(0) / 512);
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) >= H * glm53f::kMlaNope, "q");
  TORCH_CHECK(kvb.is_contiguous() && kvb.size(1) == 512, "kvb");
  TORCH_CHECK(q_lat.is_contiguous() && q_lat.numel() >= (long)M * H * glm53f::kMlaLat, "q_lat");
  glm53f::mla_absorb(cb(q), q.stride(0), cb(kvb), H, M, mb(q_lat), glm53f::MlaKind(kind), cur());
}

void vup(torch::Tensor o_lat, torch::Tensor kvb, torch::Tensor o, int kind) {
  const int M = int(o_lat.size(0));
  TORCH_CHECK(o_lat.is_contiguous() && kvb.is_contiguous() && o.stride(1) == 1, "vup layout");
  glm53f::mla_vup(cb(o_lat), cb(kvb), M, mb(o), o.stride(0), glm53f::MlaKind(kind), cur());
}

// x [M, H, 512] → o [M, ≥ H·256] (row stride o.stride(0)); H = kvb rows / 512
void vup_heads(torch::Tensor x, torch::Tensor kvb, torch::Tensor o, int kind) {
  const int M = int(x.size(0)), H = int(kvb.size(0) / 512);
  TORCH_CHECK(x.is_contiguous() && x.size(1) == H && kvb.is_contiguous() && o.stride(1) == 1, "vup_heads layout");
  glm53f::mla_vup_heads(cb(x), H, cb(kvb), M, mb(o), o.stride(0), glm53f::MlaKind(kind), cur());
}

// p0 / p1 [M, ≥ 32·256] row views (own strides), l0 / l1 [M, ≥32] fp32 (one stride) → o [M, ≥ 8192]
void merge_v(torch::Tensor p0, torch::Tensor l0, torch::Tensor p1, torch::Tensor l1, torch::Tensor o) {
  TORCH_CHECK(p0.stride(1) == 1 && p1.stride(1) == 1 && l0.stride(0) == l1.stride(0) && o.stride(1) == 1, "merge_v");
  glm53f::mla_merge_v(cb(p0), l0.data_ptr<float>(), cb(p1), l1.data_ptr<float>(), p0.stride(0), p1.stride(0),
                      l0.stride(0), int(p0.size(0)), mb(o), o.stride(0), cur());
}

long ws_bytes() { return long(glm53f::mla_ws_bytes()); }

// q_lat [M, H, 512]; cnt / o_lat / o32 / part / lse: empty tensors to skip; part: bf16 or fp32 [M, H, 512]
void attn(torch::Tensor q_lat, torch::Tensor list, torch::Tensor cnt, torch::Tensor slot, torch::Tensor kv,
          torch::Tensor table, int page_shift, long slot_rows, int split, int rank, torch::Tensor o_lat,
          torch::Tensor o32, torch::Tensor part, torch::Tensor lse, torch::Tensor ws, int kind) {
  const int M = int(list.size(0)), H = int(q_lat.size(1));
  TORCH_CHECK(list.dtype() == torch::kInt32 && list.is_contiguous() && slot.dtype() == torch::kInt32, "list / slot");
  TORCH_CHECK(q_lat.is_contiguous() && q_lat.dim() == 3 && q_lat.size(0) == M, "q_lat");
  TORCH_CHECK(cnt.numel() == 0 || (cnt.dtype() == torch::kInt32 && cnt.numel() == M), "cnt");
  TORCH_CHECK(ws.numel() == 0 || ws.nbytes() >= glm53f::mla_ws_bytes(), "ws");
  glm53f::MlaOut out;
  out.o = o_lat.numel() ? mb(o_lat) : nullptr;
  out.o32 = o32.numel() ? o32.data_ptr<float>() : nullptr;
  out.part = part.numel() ? part.data_ptr() : nullptr;
  out.part_bf16 = part.numel() && part.dtype() == torch::kBFloat16;
  out.lse = lse.numel() ? lse.data_ptr<float>() : nullptr;
  glm53f::mla_attn(cb(q_lat), H, list.data_ptr<int>(), int(list.size(1)), cnt.numel() ? cnt.data_ptr<int>() : nullptr,
                   slot.data_ptr<int>(), M, cache(kv, table, page_shift, slot_rows, split, rank), out,
                   ws.numel() ? ws.data_ptr() : nullptr, glm53f::MlaKind(kind), cur());
}

// p0 / p1 [M, ≥32, 512] views (row stride p.stride(0)), l0 / l1 [M, ≥32] fp32 → o_lat [M, 32, 512] (and / or o32)
void merge(torch::Tensor p0, torch::Tensor l0, torch::Tensor p1, torch::Tensor l1, torch::Tensor o_lat,
           torch::Tensor o32) {
  TORCH_CHECK(p0.stride(0) == p1.stride(0) && l0.stride(0) == l1.stride(0) && p0.dtype() == p1.dtype(), "merge");
  glm53f::mla_merge(p0.data_ptr(), l0.data_ptr<float>(), p1.data_ptr(), l1.data_ptr<float>(), p0.stride(0),
                    l0.stride(0), p0.dtype() == torch::kBFloat16, int(p0.size(0)), o_lat.numel() ? mb(o_lat) : nullptr,
                    o32.numel() ? o32.data_ptr<float>() : nullptr, cur());
}

void kv_store(torch::Tensor kvn, torch::Tensor slot, torch::Tensor pos, torch::Tensor kv, torch::Tensor table,
              int page_shift, long slot_rows, int split, int rank) {
  glm53f::mla_kv_store(cb(kvn), kvn.stride(0), slot.data_ptr<int>(), pos.data_ptr<int>(), int(kvn.size(0)),
                       cache(kv, table, page_shift, slot_rows, split, rank), cur());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("absorb", &absorb);
  m.def("vup", &vup);
  m.def("vup_heads", &vup_heads);
  m.def("merge_v", &merge_v);
  m.def("ws_bytes", &ws_bytes);
  m.def("attn", &attn);
  m.def("merge", &merge);
  m.def("kv_store", &kv_store);
  m.def("patch", [](const std::string& n, bool on) { glm53f::patch::set(n, on); });
  m.def("patch_on", [](const std::string& n) { return glm53f::patch::on(n); });
}
