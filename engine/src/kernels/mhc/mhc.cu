// mhc.cu — GLM mHC (contract, arithmetic and the GLM / ERNIE differences: mhc.h). Pre, post + pre and the layer-0 pre
// are the common library's schedules (kernels/mhc/mhc_lib.cuh) under GLM's policy, chosen here by the step kind and
// the patch switches (P2407 mhc_pf_tw, P2408 mhc_pf_discard, P2409 mhc_dec_early, P2417 mhc_fn_cpa); the head (last post + hc_contract +
// model.norm) is this engine's, written with the library's helpers.
#include "kernels/mhc/mhc.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/mhc/mhc_lib.cuh"
#include "model/patches.h"

namespace glm53f::mhc {

namespace {
namespace lib = mhclib;
using lib::hi16;
using lib::lo16;
using lib::pack2;
using lib::post1;
using lib::rbf;
using lib::unpack8;

bool g_base = false;
int g_pf_nb = 4;  // P2407: row blocks a CTA (G53_MHC_PF_NB 2 / 4)

// ---- head: the last post + hc_contract (+ model.norm): one CTA (256 threads) a row ------------------------------------
__global__ void __launch_bounds__(256) k_head(const bf16* __restrict__ out, const bf16* R, const float* __restrict__ post,
                                              const float* __restrict__ comb, bf16* Rout, const bf16* __restrict__ nw,
                                              bf16* h) {
  __shared__ float red[8];
  const int m = blockIdx.x, tid = threadIdx.x;
  lib::griddep_wait();  // post / comb / R / out come from earlier kernels
  float c[16], p[4];
#pragma unroll
  for (int i = 0; i < 16; i++) c[i] = comb[(size_t)m * 16 + i];
#pragma unroll
  for (int i = 0; i < 4; i++) p[i] = post[(size_t)m * 4 + i];
  float hv[16];
#pragma unroll
  for (int c8 = 0; c8 < 2; c8++) {
    const int h0 = tid * 16 + c8 * 8;
    float xi[4][8], o[8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(R + (size_t)m * kHcDim + j * kHidden + h0), xi[j]);
    unpack8(*reinterpret_cast<const uint4*>(out + (size_t)m * kHidden + h0), o);
    float rb[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t wv[4];
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        wv[k / 2] = pack2(post1(c, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]),
                          post1(c, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]));
        rb[j][k] = lo16(wv[k / 2]), rb[j][k + 1] = hi16(wv[k / 2]);
      }
      if (Rout) *reinterpret_cast<uint4*>(Rout + (size_t)m * kHcDim + j * kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    }
#pragma unroll
    for (int k = 0; k < 8; k++)
      hv[c8 * 8 + k] = rbf(__fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(rb[0][k], rb[1][k]), rb[2][k]), rb[3][k]), 0.25f));
  }
  lib::griddep_launch();
  uint32_t o[8];
  if (nw) {
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) s2 = __fmaf_rn(hv[i], hv[i], s2);
    const float rs = lib::norm_rs<Policy>(lib::block_sum256<false>(s2, red));
    float w[16];
    unpack8(*reinterpret_cast<const uint4*>(nw + tid * 16), w);
    unpack8(*reinterpret_cast<const uint4*>(nw + tid * 16 + 8), w + 8);
#pragma unroll
    for (int i = 0; i < 8; i++)
      o[i] = pack2(__fmul_rn(rbf(__fmul_rn(hv[2 * i], rs)), w[2 * i]), __fmul_rn(rbf(__fmul_rn(hv[2 * i + 1], rs)), w[2 * i + 1]));
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = pack2(hv[2 * i], hv[2 * i + 1]);
  }
  uint4* d = reinterpret_cast<uint4*>(h + (size_t)m * kHidden + tid * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// MODE: 0 pre on a stored R · 1 post + pre, x = r (dec rule) · 2 layer-0 pre on e · 3 post + pre, x = bf16(r) (prefill)
// rows [r0, r0 + M) of buffers whose row 0 the pointers are at (in: [·][4096], R: [·][16384], post / comb, inp)
template <int MODE>
void run(const MhcW& m, const bf16* in, bf16* R, int r0, int M, float* post, float* comb, bf16* inp, Kind k,
         cudaStream_t s) {
  if (M <= 0) return;
  const void* w = MODE == 2 ? static_cast<const void*>(m.fnb) : static_cast<const void*>(m.fnq);
  if (!w) qlog::fail("mhc", MODE == 2 ? "layer-0 pre on a mixer without fnb" : "mixer not uploaded");
  lib::Args a = lib::make_args(w, m.sb, m.nw, in, R, r0, M, post, comb, inp);
  if (g_base) return lib::base<Policy, MODE>(a, s);
  // P2417: the schedules' cpa forms — the chunk's fn by cp.async pieces instead of the bulk copy (the same bits; the
  // bulk forms are never launched then: their first launch raises the context's stack limit, mhc_lib.cuh cpa_load)
  const bool cpa = patch::on(patch::mhc_fn_cpa);
  if constexpr (MODE == 3 || MODE == 2) {
    if ((MODE == 3 || k == Kind::prefill) && patch::on(patch::mhc_pf_tw))  // P2407 (P2408)
      return lib::pf2<Policy, MODE>(a, g_pf_nb, patch::on(patch::mhc_pf_discard), s, cpa);
  }
  if constexpr (MODE == 3) {
    lib::pf<Policy, MODE>(a, 2, s, cpa);
  } else {
    a.early = k == Kind::dec && patch::on(patch::mhc_dec_early);  // P2409
    lib::chunk_rows<Policy, MODE>(a, k == Kind::prefill ? lib::kPfRB : lib::kDecRB, true, s, cpa);
  }
}

float bf2f(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

MhcW upload_host(const uint16_t* fn, const float* base, const float* scale, const void* norm, bool norm_f32,
                 bool broadcast) {
  std::vector<uint16_t> nw(kHidden);
  for (int i = 0; i < kHidden; i++)
    nw[i] = norm_f32 ? lib::bf16_bits_rn(static_cast<const float*>(norm)[i]) : static_cast<const uint16_t*>(norm)[i];
  const auto x = lib::upload<Policy>([&](int n, int q) { return bf2f(fn[size_t(n) * kHcDim + q]); }, base, scale,
                                     nw.data(), broadcast);
  return MhcW{static_cast<uint16_t*>(x.fnq), x.fnb, x.sb, x.nw};
}

MhcW upload(const Weights& W, const std::string& prefix, bool ffn, bool broadcast) {
  const std::string p = prefix + (ffn ? "hc_ffn_" : "hc_attn_");
  const std::string nn = prefix + (ffn ? "post_attention_layernorm.weight" : "input_layernorm.weight");
  auto need = [&](const std::string& n, const char* dt, size_t bytes) {
    const auto& t = W.info(n);
    if (t.dtype != dt || W.local_bytes(n) != bytes) qlog::fail("mhc", "%s: %s, %llu bytes (want %s, %zu)", n.c_str(),
                                                               t.dtype.c_str(), (unsigned long long)W.local_bytes(n), dt, bytes);
  };
  need(p + "fn", "BF16", size_t(kMix) * kHcDim * 2);
  need(p + "base", "F32", kMix * 4);
  need(p + "scale", "F32", 3 * 4);
  const bool nf32 = W.info(nn).dtype == "F32";
  need(nn, nf32 ? "F32" : "BF16", size_t(kHidden) * (nf32 ? 4 : 2));
  const auto fn = W.slice(p + "fn"), base = W.slice(p + "base"), scale = W.slice(p + "scale"), nw = W.slice(nn);
  return upload_host(reinterpret_cast<const uint16_t*>(fn.data()), reinterpret_cast<const float*>(base.data()),
                     reinterpret_cast<const float*>(scale.data()), nw.data(), nf32, broadcast);
}

void release(MhcW& m) {
  cudaFree(m.fnq), cudaFree(m.fnb), cudaFree(m.sb), cudaFree(m.nw);
  m = MhcW{};
}

void reserve(int max_rows) {
  lib::reserve<Policy>(max_rows);
  if (const char* e = std::getenv("G53_MHC_PF_NB")) pf_blocks(std::atoi(e));
}

void pre_embed(const MhcW& m, const bf16* e, bf16* R, int M, float* post, float* comb, bf16* inp, Kind k,
               cudaStream_t s) {
  run<2>(m, e, R, 0, M, post, comb, inp, k, s);
}
void post_pre(const MhcW& m, const bf16* out, bf16* R, int M, float* post, float* comb, bf16* inp, Kind k,
              cudaStream_t s) {
  if (k == Kind::prefill) run<3>(m, out, R, 0, M, post, comb, inp, k, s);
  else run<1>(m, out, R, 0, M, post, comb, inp, k, s);
}
void pre(const MhcW& m, const bf16* R, int M, float* post, float* comb, bf16* inp, Kind k, cudaStream_t s) {
  run<0>(m, nullptr, const_cast<bf16*>(R), 0, M, post, comb, inp, k, s);
}
void head(const bf16* out, const bf16* R, const float* post, const float* comb, int M, bf16* Rout, const bf16* norm_w,
          bf16* h, cudaStream_t s) {
  if (M <= 0) return;
  lib::launch_pdl(k_head, dim3(M), 256, 0, s, out, R, post, comb, Rout, norm_w, h);
}

void post_pre_rows(const MhcW& m, const Step& st, int r0, int n, Kind k, cudaStream_t s) {
  if (k == Kind::prefill) run<3>(m, st.out, st.R, r0, n, st.post, st.comb, st.inp, k, s);
  else run<1>(m, st.out, st.R, r0, n, st.post, st.comb, st.inp, k, s);
}
void pre_embed_rows(const MhcW& m, const Step& st, int r0, int n, Kind k, cudaStream_t s) {
  run<2>(m, st.out, st.R, r0, n, st.post, st.comb, st.inp, k, s);
}
void head_rows(const Step& st, int r0, int n, bf16* Rout, const bf16* norm_w, bf16* h, cudaStream_t s) {
  if (n <= 0) return;
  const size_t o = size_t(r0);
  lib::launch_pdl(k_head, dim3(n), 256, 0, s, st.out + o * kHidden, st.R + o * kHcDim, st.post + o * 4, st.comb + o * 16,
                  Rout ? Rout + o * kHcDim : nullptr, norm_w, h + o * kHidden);
}

void force_base(bool on) { g_base = on; }
float* workspace() { return lib::g_ws; }
size_t workspace_bytes() { return lib::ws_bytes(); }
void pf_blocks(int nb) { g_pf_nb = nb == 2 ? 2 : 4; }

}  // namespace glm53f::mhc
