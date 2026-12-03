// vision.h — GLM-5.3-Flash vision tower kernels (model/vision.cc runs them): the W4A16 NVFP4 / bf16 prefill GEMM with
// bias / scale / SwiGLU epilogues, the q/k RMSNorm + 2-D RoPE, RMSNorm with the residual add, LayerNorm + GELU, the pixel
// normalization, and the engine hook that puts given embeddings into a step's embedding rows. The MXFP8 W8A8 attention
// projections run on kernels/gemm (kGemmMxfp8A8), the bidirectional per-sequence attention (16 heads × 64) on the common
// vision library (kernels/vision/vit.h vit::attn with kVitShape below: this kernel's former k_attn, the same bits).
//
// Behaviour = zai upstream vLLM @1b9e16f vllm/models/glm5next/common/multimodal.py (Glm5NextVisionTransformer); the
// formats as the checkpoint labels them (config quantization_config: visual attn qkv / proj MXFP8 → W8A8, mlp + merger
// W4A16_NVFP4 → bf16 activations, the rest bf16). Rounding placement is ours (lossless: fp32 everywhere inside a kernel,
// one bf16 rounding at its output), deterministic, batch-invariant (a row's / a sequence's bits never depend on the
// other rows of the call):
//   vis_gemm   y[m, f] = epi(acc · α[f] + b[f]),  acc = Σ_k x[m, k] · w[f, k] (fp32, one m16n8k16 bf16 MMA chain over
//              k in ascending order, whatever M or the tile); NVFP4 w = e2m1 · e4m3 (exact in bf16; computed as
//              (e2m1 · 2^-126) · (s · 2^119) = w · 2^-7, α = 128 · weight_scale_2), bf16 w as stored (α = 1)
//              epi: bf16 | SwiGLU with the clamp (SiluAndMulWithClamp, limit 10): g = bf16(v_g), u = bf16(v_u),
//              y = bf16(bf16(silu(min(g, 10))) · clamp(u, ±10))
//   attention  (vit::attn) per sequence (one image / one video temporal group), per head h of 16: o = softmax(q kᵀ / 8) v
//              — S fp32, the online softmax fp32 (exp2), P bf16 for the PV MMA (FlashAttention-2's form), o = bf16(acc / l)
//   vis_qk_rope   q, k per head (64): x̂ = x · rsqrt(mean(x²) + 1e-5) · w (fp32), then NeoX RoPE over all 64 dims
//              (pairs i, i + 32; cos / sin bf16 from the table: dims 0–15 the patch row's frequencies, 16–31 its
//              column's — upstream rot_pos_emb + fused_qk_norm_rope), one bf16 rounding
//   vis_add_rms   r = bf16(x + r) (the residual stream), y = bf16(r · rsqrt(mean(r²) + eps) · w)
//   vis_ln_gelu   y = bf16(gelu_erf(bf16(LayerNorm(x; w, b, 1e-5))))
//   vis_pixels    x[p, c·392 + j] = bf16(table[c][byte]) (the processor's f32 normalization), zero pad to ldx
#pragma once
#include <cstdint>

#include "core/common.h"
#include "kernels/vision/vit.h"

namespace glm53f::vis {

constexpr int kPatch = 1176;       // 3 · 2 · 14 · 14 bytes a patch row
constexpr int kPatchK = 1216;      // the patch-embed K padded to the GEMM's 64
constexpr int kDim = 1024, kHeads = 16, kHeadDim = 64, kInter = 4096;
constexpr int kOut = 4096, kMergeInter = 10240;
constexpr float kSwiglu = 10.f;
constexpr int kRopeMax = 8192;     // rope table positions (a grid side is far below)

// ---- the GEMM -----------------------------------------------------------------------------------------------------
enum WFmt : int { kWBf16 = 0, kWNvfp4 = 1 };
enum Epi : int { kEpiBf16 = 0, kEpiGlu = 1 };
// A packed weight: features (rows) in n8 tiles T, K in 64-blocks kb; lane l = (g = l >> 2, t = l & 3):
//   nvfp4 codes [N/8][K/64][32 l][8 B]: byte 2s / 2s + 1 = feature 8T + g, k = 64kb + 16s + 2t … +1 / 64kb + 16s + 8 +
//         2t … +1 (low nibble the lower k); scales [N/8][K/64][8 g][4 s] bf16 = e4m3 · 2^119 (exact)
//   bf16  w [N/8][K/64][4 s][32 l][2 regs] bf16x2 (reg 0: feature 8T + g, k 64kb + 16s + 2t, +1; reg 1: k + 8)
//   glu: packed tile 2p = gate features 8p … 8p + 7, tile 2p + 1 = up features 8p … 8p + 7; output N/2 features
//   alpha / bias fp32 [N] in packed order (alpha: 128 · weight_scale_2 for nvfp4, 1 for bf16; bias 0 where none)
struct VLin {
  int fmt = kWBf16, n = 0, k = 0, glu = 0;
  uint8_t* w = nullptr;      // device: codes (nvfp4) / bf16 words
  uint8_t* s = nullptr;      // device: nvfp4 scales
  float* alpha = nullptr;    // device [n]
  float* bias = nullptr;     // device [n]
};
size_t vlin_wbytes(int fmt, int n, int k);
size_t vlin_sbytes(int fmt, int n, int k);
// Host-side packing into the layout above. nvfp4: mats = 1 (codes [n][k/2], scales e4m3 [n][k/16]) or 2 (glu: gate,
// up — each [n/2] rows); bf16: src [n][k_src] (k_src ≤ k, zero columns past it).
void vlin_pack_nvfp4(int n, int k, int mats, const uint8_t* const* codes, const uint8_t* const* scales, uint8_t* w,
                     uint8_t* s);
void vlin_pack_bf16(int n, int k, int k_src, const uint16_t* src, uint8_t* w);
// y [M][ldy] bf16 (glu: N/2 features), x [M][ldx] bf16 (ldx ≥ k, multiple of 8). M any.
void vis_gemm(const VLin& L, const bf16* x, int ldx, int M, bf16* y, int ldy, int epi, cudaStream_t s);

// ---- attention (the common library: vit::attn_tiles, vit::attn) ------------------------------------------------------
// qkv [P][3072] bf16 (q ‖ k ‖ v, head-major 64), o [P][1024]: the tower's one GPU holds all 16 heads
inline constexpr vit::AttnShape kVitShape{kHeads, 3 * kDim, kDim, 2 * kDim, kDim};

// ---- small ops ------------------------------------------------------------------------------------------------------
// cos / sin [kRopeMax][16] bf16 each: bf16(cos(fp32(t) · inv_freq_j)), inv_freq_j = 1 / 10000^(2j / 32) (fp32)
void vis_rope_table(bf16* cos, bf16* sin, cudaStream_t s);
// qkv [P][3072]: q / k of each head normalized + rotated in place; pos int16x2 [P] = (row, column) of the patch
void vis_qk_rope(bf16* qkv, int P, const bf16* qw, const bf16* kw, const short2* pos, const bf16* cos, const bf16* sin,
                 cudaStream_t s);
// r [P][1024] residual (in / out), x [P][1024] the sublayer output to add (nullptr: none), y [P][1024]
void vis_add_rms(const bf16* x, bf16* r, const bf16* w, float eps, bf16* y, int P, cudaStream_t s);
// x, y [M][4096]
void vis_ln_gelu(const bf16* x, const bf16* w, const bf16* b, bf16* y, int M, cudaStream_t s);
// bytes [P][1176] (device), table fp32 [3][256] (device) → x [P][ld] bf16 (cols ≥ 1176 zero)
void vis_pixels(const uint8_t* bytes, const float* table, bf16* x, int ld, int P, cudaStream_t s);

// ---- the engine hook (model.cc: prefill rows whose input embedding is given) ----------------------------------------
// e [M][H] (this rank's embedding partial, before the all-reduce): for i < n with r0 ≤ rows[i] < r0 + m,
// e[rows[i]] = emb ? emb[i] : 0 (the embedding on one rank, zeros on the other: the bf16 all-reduce sums x + 0 = x).
void vis_put_rows(bf16* e, int H, const int* rows, int n, int r0, int m, const bf16* emb, cudaStream_t s);

}  // namespace glm53f::vis
