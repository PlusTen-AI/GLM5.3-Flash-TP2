// layer.h — one GLM-5.3-Flash decoder layer's weights on this rank and the step's activation buffers (model.h has the
// forward; layer.cc the op table on core/program, weights_glm.cc the loading).
#pragma once
#include "kernels/gemm/gemm.h"
#include "kernels/indexer/indexer.h"
#include "kernels/kda/kda.h"
#include "kernels/linear/linear.h"
#include "kernels/mhc/mhc.h"
#include "kernels/moe/moe.h"
#include "model/model.h"

namespace glm53f {

struct LayerW {
  int L = 0;
  bool dsa = false, moe = false;
  mhc::MhcW mix_attn, mix_ffn;  // hc_attn_* + input_layernorm · hc_ffn_* + post_attention_layernorm
  // KDA (34 layers): q‖k‖v and o MXFP8 W8A8; b, f_a, f_b, g_a, g_b bf16; conv / gate / norm parameters
  GemmLin qkv, o;
  Lin b, fa, fb, ga, gb;
  KdaW kda;
  // DSA (11 layers): q_a‖kv_a, q_b, o FP8 block W8A8; norms; kv_b bf16 [16384][512] (this rank's heads); indexer
  GemmLin qkva, qb, dso;
  GemmLin qbf;      // q_b whole (all 64 heads, P2015's prefill path; empty when the patch is off at load)
  bf16 *qa_norm = nullptr, *kva_norm = nullptr;
  bf16* kvb = nullptr;   // this rank's 32 heads' kv_b rows [16384][512] (a view into kvbf)
  bf16* kvbf = nullptr;  // kv_b whole [32768][512] (P2015's absorb, the prefill V-space merge)
  Lin iwq, iwk, igate;
  IdxW idx;
  // FFN: dense (0–2) gate‖up / down MXFP8; MoE (3–44) shared gate‖up / down FP8 block + routed experts
  GemmLin gu, down;
  moe::MoeW* experts = nullptr;
  bf16* router = nullptr;
  float* bias = nullptr;
};

// The step's activations, [max_rows][…] each (row bytes in the comments), and their program buffer ids.
struct Engine::Bufs {
  bf16 *E, *R, *X, *O;            // embed 8 KiB · residual streams [4][4096] 32 KiB · sublayer input / output 8 KiB
  float *PO, *CO;                 // mHC post [4] · comb [16]
  bf16 *QKV, *BT, *FA, *GA, *GF, *GZ, *CORE;  // KDA: 24 KiB · 64 B · 256 B · 256 B · 8 KiB · 8 KiB · 8 KiB
  uint8_t *AQ, *AQS;              // dense SwiGLU quantized (MXFP8): 6144 B + 192 B
  uint8_t *SQ, *SQS;              // shared SwiGLU quantized (FP8 block): 1024 B + 32 B
  bf16* SH;                       // shared expert output 8 KiB
  bf16 *QKA, *QC, *KVN, *QB, *QI, *KR, *IG;  // DSA: 4 KiB · 3 KiB · 1 KiB · q_b out 32 KiB (row stride 16384: own
                                              // heads in cols 0…8191, P2015 all 64) · 8 KiB · 256 B · 256 B
  float *IW, *WQ;                 // indexer head weights fp32 [32] (in / scaled)
  uint8_t* Q8;                    // [32][128] e4m3
  IdxCand *CAND, *CAND2;          // [512] · [2][512] (a lane's rank blocks at 2·r0 rows)
  int *IDX, *CNT;                 // [kIdxLd] · [1]
  bf16 *QLAT, *OLAT, *V;          // own heads' q_lat [32][512] · merged o_lat [32][512] (prefill: the partial's V of
                                  // all heads [64][256]) · v [8192]
  bf16 *QX, *PART;                // [64][512]: all heads' q_lat, then the peer's partials ([2][32][512] by rank;
                                  // prefill: V partials [2][32][256] in the row's first half) · this
                                  // rank's partial of all 64 heads over its tokens
  float *LSE, *LX;                // [64]: the partial's lse · the peer's lse ([2][32] by rank)
  bf16 *HN, *HR;                  // final hidden 8 KiB · head rows [logit_rows][4096]
  float *LOGH, *LOG;              // [logit_rows][kVocabHalf] · [logit_rows][kVocab]
  int *IDS_T;                     // taps: expert ids [8]
  float* WTS_T;                   // taps: routing weights [8]
  // program buffer ids
  int bE, bR, bX, bO, bPO, bCO, bQKV, bBT, bFA, bGA, bGF, bGZ, bCORE, bAQ, bSQ, bSH, bQKA, bQC, bKVN, bQB, bQI, bKR,
      bIG, bIW, bWQ, bQ8, bCAND, bCAND2, bIDX, bQLAT, bOLAT, bV, bHN, bHEAD, bMLA, bIDXC, bKDA, bQX, bPART, bLX;
};

}  // namespace glm53f
