// gemm.h — format GEMMs y[M, n] = x[M, k] · Wᵀ: one skeleton (gemm_dec.cuh: decode + mid, gemm_pf.cuh: prefill) ×
// format policies (gemm_fmt.cuh). A policy defines only the weight tile word → MMA operand (exact dequant or the FP8
// operand), the activation tile form, the MMA kind and the 128-k group promotion; every regime, hook and schedule is
// the skeleton's. bf16 weights stay in kernels/linear; a bf16 / EXL3 policy can be added here later (gemm_fmt.cuh).
//
// Formats (GLM-5.3-Flash checkpoint, docs/model.md):
//   kGemmMxfp8 : KDA q/k/v/o, dense gate/up/down, lm_head — e4m3 [n, k] · ue8m0 per [1, 32] → W8A16: the weight
//                dequantized exactly to bf16 (e4m3 · 2^(s−127)), bf16 activation, bf16 m16n8k16 MMA, fp32 accumulate.
//                No activation quantization (the official MXFP8 dynamic activation is an approximation we leave out).
//   kGemmMxfp8A8: the same MXFP8 weights as labelled, W8A8 (boss 11-30: native MMA): the activation quantized to MXFP8
//                (e4m3 · ue8m0 per 32 along K; upstream vLLM _mxfp8_e4m3_quantize_torch: sb = clamp(ceil(log2(
//                max(amax, FLT_MIN) · fl(1/448))) + 127, 0, 254), q = e4m3(x / 2^(sb − 127))), m16n8k32
//                kind::mxf8f6f4.block_scale with both ue8m0 scales in hardware, fp32 accumulate. The model's default for
//                the MXFP8 layers (gemm_upload); kGemmMxfp8 (W8A16) stays, unused.
//   kGemmFp8b  : DSA q_a/kv_a/q_b/o, shared expert gate/up/down — e4m3 [n, k] · fp32 per [128, 128] → W8A8 as the
//                official FP8_PB_WO path (modelopt.py resolve: kFp8Static128BlockSym × kFp8Dynamic128Sym, QuantFP8
//                use_ue8m0 = False): activation per token per 128-k group, s = max(amax, 1e-10) / 448 (fp32 IEEE
//                division), q = e4m3_rn(clamp(x / s, ±448)); per 128-k group the unit-scale m16n8k32 e4m3 MMA chain
//                from 0 (4 MMAs), then acc = fma(stage, sw · sa, acc) — b12x block_fp8 (dense: _accumulate_block_fp8_stage,
//                gemv: acc + d · (rhs_scale · lhs_scale)). The checkpoint's fp32 scales are not powers of two in general,
//                so the hardware's UE8M0 block scaling (ERNIE's f8 kernels) does not apply; the promotion is in fp32.
//
// One arithmetic rule a regime, fixed by (format, n, k) alone (deterministic, batch-invariant):
//   · weight rows are the MMA's A side (16-row tiles, packed at upload), tokens the B side (n8 tiles);
//   · mxfp8 (W8A16) / mxfp8_a8 (W8A8): the k32 blocks in ascending k chained straight into one fp32 accumulator from 0
//     (W8A16: two bf16 k16 steps a block; W8A8: one block-scaled k32 MMA; the same k → slot permutation on both
//     operands);
//     fp8b: a 128-k group = 4 k32 blocks in ascending k, its MMA chain into a stage accumulator from 0, then
//     acc = fma(stage, sw·sa, acc) — groups in ascending k;
//   · dec kind (decode ≤ 16, mid 17–128, any M of a verify / draft step): the chain over K split z's range (L.split,
//     from the shape at upload, never from M), the S partials summed v = p0, v += p1 … in split order (thread-block
//     cluster through distributed shared memory). Decode and mid are one kernel with different token tiles: a row's
//     bits never depend on M, the kernel or the other rows.
//   · prefill kind (chunks > 128 rows; the caller's flag, never inferred from M): one chain over all K (no split) —
//     its own order, deterministic and chunk-size invariant; equal to the dec bits where L.split == 1.
//   · output rounding and epilogues at the store (both kinds): bf16(v) | fp32 v | bf16(bf16(v) + e) | SwiGLU with the
//     official clamp (SiluAndMulWithClamp: g = min(h_g, L), u = clamp(h_u, ±L), bf16(bf16(g / (1 + expf(−g))) · u),
//     h = bf16(v)) | the same SwiGLU quantized as the next fp8b GEMM's activation (gemm_act_quant's arithmetic).
//
// Kernel ladder (docs/ladder.md), as built in this first version:
// Family: format GEMM  Format: MXFP8 W8A16, FP8 block W8A8  Regimes: decode ≤16 | mid 17–128 | prefill >128 | (long
// ctx: n/a)
// - One entry per regime with a step-kind flag from the model (dec / prefill); M picks tiles only inside a kind. [gemm()]
// - Floor per regime from tools/floor.py (bytes, FLOPs); stop within 20–25 %. [tests/test_gemm.py prints ms vs floor]
// - Bits: decode + mid = base chains and fold order (rows alone == batched); prefill owns its order (ref gate).
// - v1 hooks: PDL entry (launch_dependents early, weights before griddepcontrol.wait), deep loads (8 k32 blocks a warp
//   in registers), widest lane load (16 B a lane a k32 block, packed at upload), K split with fixed fold (cluster),
//   multi-matrix entry for same input (≤ 3 weights, one grid), prologue (fp8b act quant in the CTA at M ≤ 8) and
//   epilogue (round, add, SwiGLU, next quant) slots, graph-capturable (no host sync, no allocation in a call),
//   side-stream safe (state only in the caller's GemmWs, one per stream).
// - Mid: weights from DRAM once across row tiles (a weight block's token tiles are adjacent CTAs). Per-shape winner
//   table: not yet (one rule: MT 32 at ≤ 64 rows, 64 above).
// - Prefill MXFP8 W8A8 (P624): ERNIE P103's inner loop (3 stages of 64 k, scale words in registers a group ahead).
// - Prefill: 128×128 / 128×64 / 256×64 tiles, 3–4-stage cp.async pipelines, grouped raster, group chaining (chain =
//   true: the activation before griddepcontrol.wait, the wait before the store), lanes-friendly (no collectives).
// - Tests: per regime vs torch, rows alone == batched (dec), chunk invariance (prefill). [test scope: brief]
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"

namespace glm53f {

enum GemmFmt : int { kGemmMxfp8 = 1, kGemmFp8b = 2, kGemmMxfp8A8 = 3 };
enum GemmKind : int { kGemmDec = 0, kGemmPrefill = 1 };  // the step's kind: verify / draft / decode vs prompt chunk
enum GemmEpi : int {
  kEpiBf16 = 0,  // y bf16 [M, n] = bf16(v)
  kEpiF32 = 1,   // y fp32 [M, n] = v (logits)
  kEpiAdd = 2,   // y bf16 [M, n] = bf16(bf16(v) + e)
  kEpiGlu = 3,   // glu weight: y bf16 [M, n/2] = SwiGLU(gate, up) with the clamp
  kEpiGluQ = 4,  // glu weight: the same SwiGLU quantized as the next GEMM's activation in the weight's own format:
                 // fp8b e4m3 q [M, n/2] + fp32 qs [M, n/256]; mxfp8_a8 e4m3 q + ue8m0 qs [M, n/64]
};
constexpr float kSwigluLimit = 10.f;  // config swiglu_limit (checked against the config by the model)

constexpr int kGemmMaxDecRows = 128;  // a dec-kind launch covers ≤ 128 rows (more: passes of 128, same bits)
constexpr int kGemmMaxParts = 3;      // weights on one activation in one launch

// One weight on this rank, packed for the kernels (both kinds read the same copy):
//   w: [npad/16][k/32][512 B] — 16-row tile T, k32 block kb, lane (g = lane>>2, t = lane&3) 16 B:
//      mxfp8: row 16T+g k 32kb+8t … +7 ‖ row 16T+g+8 same k (kernels/linear's MXFP8 layout)
//      mxfp8_a8: the m16n8k32 A operand a0 … a3 = row 16T+g k 32kb+8t … +3 | row 16T+g+8 same | row 16T+g k
//             32kb+8t+4 … +7 | row 16T+g+8 same (fmt_mxfp8_a8's slot permutation, in the MMA's register order)
//      fp8b : row 16T+g k 4t … | row 16T+g+8 k 4t … | row 16T+g k 16+4t … | row 16T+g+8 k 16+4t … (the m16n8k32 A
//             fragment a0 … a3)
//   s: mxfp8 [npad/16][k/32][16 B] ue8m0 (byte 2g = row 16T+g, 2g+1 = row 16T+g+8);
//      mxfp8_a8 [npad/16][k/128][16 rows][4 k32 blocks] ue8m0 (a lane's row, 4 blocks: one 32-bit word; still 16 B a
//      tile a k32 block, a tile's scales contiguous from any 128-k boundary);
//      fp8b  [npad/16][k/128] fp32 (the tile's 128-row block scale; a tile never straddles a block)
//   glu: n = 2d rows [gate d ‖ up d] packed per 64-row block b as gate rows 32b … 32b+31 then up rows 32b … 32b+31
//        (so a decode CTA's block, a prefill tile, holds both halves of its output features)
struct GemmLin {
  int fmt = 0, n = 0, k = 0, npad = 0, split = 1, glu = 0;
  uint8_t* w = nullptr;
  uint8_t* s = nullptr;
};

// From host bytes: w e4m3 [n, k] row-major; s mxfp8 ue8m0 [n, k/32], fp8b fp32 per part: parts (row counts summing to
// n, each a multiple of 128 but the last) with scales [cdiv(part, 128), k/128] (a fused q_a ‖ kv_a: two parts).
// glu: rows [gate n/2 ‖ up n/2] (parts as given). split 0: from the shape.
GemmLin gemm_make(int fmt, int n, int k, const uint8_t* w, const std::vector<const void*>& s,
                  const std::vector<int>& parts, int glu = 0, int split = 0);
// This rank's slices of `names` ("…weight"; "…weight_scale" beside each: U8 → MXFP8 (W8A8; a16: W8A16), F32 → FP8
// block), concatenated along n in the given order; glu: names = {gate, up}.
GemmLin gemm_upload(const Weights& W, const std::vector<std::string>& names, int glu = 0, bool a16 = false);
void gemm_free(GemmLin& L);

// The activation of a call: bf16 x [M, ldx] (mxfp8 always; fp8b / mxfp8_a8: quantized by the call), or an already
// quantized one — q e4m3 [M, ldq] with qs fp8b fp32 [M, ldq / 128] / mxfp8_a8 ue8m0 [M, ldq / 32] (4 bytes a token a
// 128-k group either way; e.g. a kEpiGluQ output, or the V-space merge's P628 rows). ldqs: the scale rows' stride in
// 4-byte words when not ldq / 128 (a row [q k bytes | qs k / 32 bytes] in one buffer: ldq = ldqs · 4 = its row
// bytes, qs = q + k; ldq % 16 == 0).
struct GemmAct {
  const bf16* x = nullptr;
  int ldx = 0;
  const uint8_t* q = nullptr;
  const void* qs = nullptr;
  int ldq = 0;
  int ldqs = 0;  // 0: ldq / 128
};
struct GemmOut {
  const GemmLin* L = nullptr;
  void* y = nullptr;  // bf16 / fp32 [M, ldy] (unused for kEpiGluQ)
  int ldy = 0;
  int epi = kEpiBf16;
  const bf16* e = nullptr;  // kEpiAdd: [M, lde]
  int lde = 0;
  uint8_t* q = nullptr;  // kEpiGluQ: e4m3 [M, ldq], qs as GemmAct's
  void* qs = nullptr;
  int ldq = 0;
};

// Per-stream scratch, reserved at load whatever the call mix (a call never allocates): the fp8b activation
// quantization of up to max_rows × max_k and the SwiGLU rows of a dec-kind kEpiGluQ (≤ 128 rows × max_d).
struct GemmWs {
  uint8_t* q = nullptr;
  void* qs = nullptr;  // 4 bytes a token a 128-k group
  bf16* h = nullptr;
  int max_rows = 0, max_k = 0, max_d = 0;
  int* cnt = nullptr;  // P623: dec-kind kEpiGluQ group tickets [16][cntld] (zero between calls)
  int cntld = 0;
};
GemmWs gemm_ws_alloc(int max_rows, int max_k, int max_d);
void gemm_ws_free(GemmWs& ws);

// outs[0 … n): weights of one format and one k on the same activation; one launch where the kind's kernel takes them
// together (dec: their splits divide the largest; prefill: one tile config), else one launch each — same bits.
// chain: the previous kernel on stream s is a gemm() on the same activation that does not write it (prefill kind:
// this launch's activation loads may start before griddepcontrol.wait, the wait moves before the store).
void gemm(int kind, const GemmOut* outs, int n, const GemmAct& a, int M, GemmWs& ws, cudaStream_t s,
          bool chain = false);
inline void gemm(int kind, const GemmOut& o, const GemmAct& a, int M, GemmWs& ws, cudaStream_t s, bool chain = false) {
  gemm(kind, &o, 1, a, M, ws, s, chain);
}
// Activation quantization of format fmt: x bf16 [M, k] (ldx) → q e4m3 [M, ldq] + qs (k % 128 == 0, ldq % 128 == 0).
// fp8b: the official per_token_group_quant_fp8 (group 128), qs fp32 [M, ldq / 128]; mxfp8_a8: MXFP8 (group 32,
// upstream _mxfp8_e4m3_quantize_torch), qs ue8m0 [M, ldq / 32]. PDL launch.
void gemm_act_quant(int fmt, const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, void* qs, cudaStream_t s);

// tests
const char* gemm_path(int kind, const GemmLin& L, int M, int epi);  // which kernel / tile a call takes
int gemm_test_pf_cfg(int cfg);  // force a prefill tile config (−1: the rule); returns the previous one

}  // namespace glm53f
