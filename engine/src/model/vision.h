// vision.h — GLM-5.3-Flash vision tower (images and video) on the rank that holds it (the table's `own:0`: rank 0; the
// other rank holds nothing and writes zeros into the given rows — model.h set_input_embeds).
//
// Behaviour = zai upstream vLLM @1b9e16f vllm/models/glm5next/common/multimodal.py Glm5NextVisionTransformer (+ the
// wrapper in common/model.py: block norms at eps 1e-6, _VISION_RMS_NORM_EPS, the post norm at vision_config's 1e-5);
// formats as the checkpoint labels them (attention qkv / proj MXFP8 W8A8 on kernels/gemm, MLP + merger W4A16 NVFP4 and
// the bf16 rest on kernels/vision). Input = the processor's patch bytes (server/media.py: smg @f23bf087
// glm53_flash.rs layout, 1176 bytes a patch = 3 channels × 2 frames × 14 × 14) and grids; per sequence (an image, or one
// temporal group of a video) the patches are ordered by 2 × 2 merge blocks, row-major.
//
//   x      = bf16(table[c][byte])                              (the processor's f32 normalization, bf16 = the wire)
//   r      = patch_embed(x)                                    (Conv3d [1024, 3, 2, 14, 14] + bias = a bf16 linear)
//   24 ×   n = RMSNorm(r += prev)  (1e-6)
//          q ‖ k ‖ v = qkv(n) + b                              (MXFP8 W8A8, kEpiAdd)
//          q, k = RoPE2D(RMSNorm_64(q, k; 1e-5))               (partial 0.5 of 64 → 16 row + 16 column frequencies)
//          o = attention(q, k, v) per sequence, 16 heads × 64, scale 1/8, bidirectional
//          r += proj(o) + b → n = RMSNorm(r) (1e-6)            (MXFP8 W8A8)
//          prev = down(SwiGLU_clamp10(gate_up(n) + b)) + b    (W4A16 NVFP4)
//   n      = RMSNorm(r += prev; post_layernorm, 1e-5)
//   d      = downsample(n viewed [P/4][2·2·1024]) + b          (Conv2d [4096, 1024, 2, 2] = a bf16 linear on the 4 rows)
//   e      = down(SwiGLU_clamp10(gate_up(GELU(LayerNorm(proj(d)))))   (merger, W4A16 NVFP4, no biases; LN 1e-5)
// e [P/4][4096] = the embeddings of the P/4 `<|image|>` rows of the prompt, in order.
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/gemm/gemm.h"
#include "kernels/vision/vision.h"

namespace glm53f {

struct VisGrid {
  int t = 1, h = 0, w = 0;  // t temporal groups (sequences) of h × w patches (h, w even)
};

struct VisionCfg {
  int max_patches = 32768;  // patches an encode call takes (the processor's largest image: 8000 tokens = 32000)
  int stage_rows = 8192;    // embedding rows a step takes (the prefill chunk)
  int mlp_rows = 8192;      // rows a pass of the MLP (the merger: × 0.4)
};

class Vision {
 public:
  // Loads the tower if this rank holds model.visual.* (else on() is false and nothing is allocated).
  Vision(const Weights& W, cudaStream_t s, const VisionCfg& c = {});
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  bool on() const { return on_; }
  const VisionCfg& cfg() const { return c_; }
  size_t bytes() const { return wbytes_ + abytes_; }  // weights + workspaces on the device

  // The processor's normalization (fp32 [3][256], host); the constructor sets the checkpoint's (CLIP mean / std,
  // rescale 1/255 — smg PixelNorm::table_f32).
  void set_norm(const float* table);
  const float* norm_host() const { return norm_.data(); }
  // patches host uint8 [P][1176], P = Σ t·h·w ≤ max_patches → out() [P/4][4096] bf16 (device; valid until the next
  // encode). Throws std::invalid_argument on a shape it cannot take (the caller's limits).
  void encode(const uint8_t* patches, const std::vector<VisGrid>& g);
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next step's given embeddings, model.h set_input_embeds)
  void stage(int r0, int n, int d0);
  const bf16* staging() const { return stage_; }

  // tests: the last encode's intermediates (device): "pixels" [P][1216], "embed" [P][1024] (patch embed out), "block0"
  // / "block23" (the residual stream after a block's MLP added), "post" [P][1024], "merge_in" [P/4][4096]
  // (downsample out); copies made during encode when taps are on
  void set_taps(bool on) { taps_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;
  const bf16* rope_cos() const { return cos_; }
  const bf16* rope_sin() const { return sin_; }

 private:
  struct Block {
    bf16 *n1 = nullptr, *n2 = nullptr, *qn = nullptr, *kn = nullptr, *qkv_b = nullptr, *proj_b = nullptr;
    GemmLin qkv, proj;
    vis::VLin gate_up, down;
  };
  VisionCfg c_;
  cudaStream_t s_ = nullptr;
  bool on_ = false;
  size_t wbytes_ = 0, abytes_ = 0;
  std::vector<float> norm_;
  std::vector<Block> B_;
  vis::VLin patch_, downs_, mproj_, mgu_, mdown_;
  bf16 *post_w_ = nullptr, *ln_w_ = nullptr, *ln_b_ = nullptr;
  bf16 *cos_ = nullptr, *sin_ = nullptr;
  // workspaces
  GemmWs gws_;
  uint8_t* d_patch_ = nullptr;
  float* d_norm_ = nullptr;
  bf16 *R_ = nullptr, *N_ = nullptr, *Q3_ = nullptr, *H_ = nullptr, *out_ = nullptr, *stage_ = nullptr;
  short2* d_pos_ = nullptr;
  int* d_tiles_ = nullptr;
  int tiles_cap_ = 0, out_n_ = 0;
  std::vector<void*> allocs_;
  bool taps_ = false;
  struct Tap {
    bf16* d = nullptr;
    std::vector<long> shape;
  };
  std::vector<std::pair<std::string, Tap>> taps_v_;
  void* dev(size_t bytes, bool weight);
  vis::VLin nvfp4(const Weights& W, const std::vector<std::string>& mats, const std::string& bias, int n_out);
  void tap(const char* name, const bf16* src, long rows, long cols);
};

}  // namespace glm53f
