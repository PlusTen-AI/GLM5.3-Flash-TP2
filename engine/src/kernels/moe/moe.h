// moe.h — GLM-5.3-Flash routed MoE on this rank (TP2, intermediate split): routing + routed experts + combine.
//
// Behaviour = zai upstream (vLLM main @1b9e16f, vllm/models/glm5next/common/model.py: Glm5NextMoE → FusedMoE with
// GroupedTopKRouter, n_group = topk_group = 1, routed_scale_mode ROUTER; shared_experts = Glm5NextMLP joined by the
// runner); expert format numerics = nvidia's NVFP4 card (local-inference-lab vLLM @8244d1c4 + b12x W4A16 @9873d7a3).
// Rounding placement is ours (lossless, never below upstream's precision, deterministic, batch-invariant):
//   router   l = x · Wrᵀ                         bf16 x, bf16 Wr [288, 4096], fp32 accumulate, fp32 logits (router_dtype
//            float32: GateLinear bf16×bf16→fp32)
//   routing  s = σ(l) = 1 / (1 + __expf(−l)) (NaN/Inf → 0), choice = s + e_score_correction_bias (noaux_tc, fp32),
//            ids = top-8 of 288 by choice (argmax rounds, ties → lower id), slot k = the k-th round, weights from the
//            unbiased s: w_k = s_k · (2.5 / Σ_k s_k) (norm_topk_prob, ×routed_scaling_factor in the router; Σ in slot
//            order; upstream grouped_topk: s · (2.5 / (Σ + 1e-20)), the same value up to Σ's summation order)
//   experts  weights w = e2m1 · e4m3 (per 16 k) · fp32 weight_scale_2, in one of two format policies (Fmt):
//            kW4A4 (fmt_nvfp4_a4.cuh, the decoder experts' `NVFP4`): activations x and h quantized to NVFP4 with the
//              checkpoint's input_scale (upstream ref_nvfp4_quant, IEEE form; gate/up: one input_scale for all experts,
//              upstream's max over experts — FlashInfer path, the auto backend on SM12x), mma kind::mxf4nvf4 block-scaled,
//              fp32 accumulate, acc · α with α = weight_scale_2 · input_scale (upstream g_alphas)
//            kW4A16 (fmt_nvfp4.cuh, the MTP experts' `W4A16_NVFP4`): exact bf16 dequant (fp4·2^-126 × s·2^119), bf16 MMA,
//              fp32 accumulate, the global scale ×128 on the fp32 sum (b12x W4A16)
//            g = bf16(acc_g · α_g), u = bf16(acc_u · α_u)                    (gate_up output, bf16 as upstream)
//            h = bf16(silu(min(g, 10)) · clamp(u, −10, 10)), silu(x) = x / (1 + exp(−x)) in fp32
//                                                     (upstream clamp: gate max only, up both sides; one bf16 rounding)
//            (kW4A4: h → NVFP4 per 16 inter with 1 / a2, a2 the down input_scale given per expert)
//            y_k = bf16(acc_d · α_d)                                         (down output, bf16, unweighted)
//   combine  routed = bf16(s), s = fma(w_k, y_k, s) over the row's 8 experts in id order (upstream's sum order is
//            free: atomics / reduction kernels) — fp32 router weights, fp32 FMA chain, one rounding (≥ upstream's
//            precision; b12x's bf16(bf16(y)·bf16(w·gs)) mode is not used)
//            out = shared ? bf16(routed + shared) : routed                  (upstream runner: shared_output + fused, bf16)
//   kDecA16 (P4004 moe_dec_a16; the decoder experts' rows that are not prompt rows — NVIDIA's recipe for this
//            checkpoint: b12x W4A16 in decode / verify, A4 only for prompt tokens, docs/model.md "NVFP4 W4A16 decode"):
//            the same stored kW4A4 experts read as W4A16 — x bf16 as is (no input_scale), weights e2m1 · e4m3 exact in
//            bf16 (·2^-7), bf16 MMA, fp32 accumulate, g = bf16(acc_g · 128·gs_g), u likewise, h = bf16(silu(min(g, 10))
//            · clamp(u, ±10)) (no NVFP4 h), y_k = bf16(acc_d · 128·gs_d), the combine as above. No second copy of the
//            experts: the A4 pair fragments are taken a byte (two k) at a time into m16n8k16 fragments (moe.cu x16).
//   This rank's partial; the caller all-reduces. Shared expert (FP8 block, kernels/gemm) is not here: pass its partial
//   output as `shared` to join as upstream does (the bf16 add is commutative), or nullptr and add it later (same bits).
//   Gate and up have their own weight_scale_2; nvidia's ModelOpt loader uses w13_weight_scale_2[:, 0] (gate's) for both
//   and warns when they differ — we apply each matrix's own (exact). In this checkpoint they are equal (layers 3, 10, 25,
//   44: 1152 / 1152 experts), so both read the same.
//
// Regimes (one entry, the caller's step kind picks the path; M only picks tiles inside a kind):
//   kDec (decode ≤ 16 and mid 17 … 128 rows): one persistent launch — router chains, routing tail, plan, gate/up items,
//        down items, slot-order combine; each distinct expert's weights read once from DRAM (row groups of 16 > 1 → L2).
//   kPrefill (any M): router tiles → top-k + row masks → scan → place (→ x quant) → gate/up 256×64 tiles → down 256×64
//        tiles with the combine in the epilogue — kW4A4: ordered chains (ERNIE P2702 / P2704: running fp32 sums in L2,
//        out-of-order pairs parked, lock-free), down tiles in passes of column blocks; kW4A16: the last of a row's 8
//        pairs per 256-column block sums them.
// Bits: every output element is one fp32 MMA chain over all of K in k order (router: 32 parts of 128 k, summed in part
// order) on exactly dequantized operands, the same in both paths — so a row's result depends only on its own data:
// dec == mid == prefill == rows alone, bitwise; chunk-size invariant; deterministic (integer tickets only order work).
//
// Day-1 checklist (docs/ladder.md):
//   Family: MoE experts + routing  Formats: fmt_nvfp4_a4 (W4A4), fmt_nvfp4 (W4A16)  Regimes: decode ≤16 | mid 17–128 |
//   prefill >128
//   - One entry per regime with a step-kind flag from the model (dec / prefill); M picks tiles only inside a kind.    ✓
//   - Floor per regime from tools/floor.py (bytes, FLOPs); stop within 20–25 %.                       test_moe.py ✓
//   - Bits: decode + mid = base chains and fold order (rows alone == batched); prefill uses the same chains.         ✓
//   - v1 hooks: PDL entry (launch_dependents early, router weights before griddepcontrol.wait) ✓, deep loads (two
//     2304-B super-chunks in flight a warp) ✓, widest lane load (16 B a lane: 512-B weight requests, gate+up / two down
//     tiles word-interleaved at pack) ✓, K split: none needed (items = 16-row pairs × full K; fold fixed) ✓,
//     multi-matrix: gate + up as one pair tile ✓, epilogues: SwiGLU in the gate/up store, global scale, combine in the
//     down store ✓, shared-expert join ✓, graph-capturable (no host sync, device plan, counters self-reset) ✓,
//     side-stream safe (scratch per stream) ✓.
//   - Mid: weights from DRAM once across row groups (adjacent items) ✓; per-shape winner table: later (tools/tune.py).
//   - Prefill: 256×64 tiles, 4-stage cp.async, 2 CTAs/SM, expert tiles adjacent in launch order (L2 sharing) ✓.
//   - Tests: activation quant vs upstream's ref (bitwise), torch emulation of the official op, mixed batch == rows
//     alone, prefill chunk split, ms vs floor, the MTP format choice. test_moe.py
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/common.h"
#include "kernels/expert/expert.h"

namespace glm53f::moe {

// MODEL shapes (config.json; per rank at TP2)
constexpr int kH = 4096;          // hidden_size: K of gate/up, N of down
constexpr int kI = 1024;          // moe_intermediate_size 2048 / 2: this rank's gate rows, up rows, down K
constexpr int kE = 288;           // n_routed_experts
constexpr int kTopK = 8;          // num_experts_per_tok
constexpr float kRouteScale = 2.5f;   // routed_scaling_factor (applied to the renormalised weights)
constexpr float kSwigluLimit = 10.f;  // swiglu_limit
constexpr int kDecMax = 128;      // kDec rows (decode + mid)

// kDecA16 (P4004): kDec's launch on kW4A4 experts computed W4A16 (above); any M (passes of kDecMax rows — rows are
// independent, the bits do not depend on the pass); the model picks it for every row that is not a prompt row
enum Kind : int { kDec = 0, kPrefill = 1, kDecA16 = 2 };
// expert format policy: kW4A16 = fmt_nvfp4 (exact bf16 dequant, bf16 MMA; the MTP experts' `W4A16_NVFP4`), kW4A4 =
// fmt_nvfp4_a4 (activations NVFP4 from input_scale, mxf4nvf4 MMA; the decoder experts' `NVFP4`)
enum Fmt : int { kW4A16 = 0, kW4A4 = 1 };

// fmt_nvfp4 expert block of one expert on this rank (bytes): gate/up 64 pairs × 32 super-chunks of 2304 B, then down
// 128 pairs × 8 super-chunks (kernels/expert/fmt_nvfp4.cuh Pairs has the layout)
constexpr size_t kUpBytes = size_t(64) * 32 * 2304;   // 4,718,592
constexpr size_t kDnBytes = size_t(128) * 8 * 2304;   // 2,359,296
constexpr size_t kExpertBytes = kUpBytes + kDnBytes;  // 7,077,888
constexpr size_t kRouterBytes = size_t(kE) * kH * 2;  // 2,359,296

struct MoeW;        // one layer's experts + router on this rank (opaque, moe.cu)
struct MoeScratch;  // per-stream scratch (opaque): calls sharing one must be stream-ordered

// 2.04 GB experts + router, contents undefined until packed. kW4A4 with P1200 moe_scale4 on (read here): the experts in
// the compressed-scale layout (kernels/expert/fmt_nvfp4_a4.cuh cs: 1.94 GB + the escape pool; −4.7 % of the expert bytes) — every
// kernel reads the same scale bytes from it, same bits.
MoeW* moe_alloc(Fmt fmt);
// device bytes of the experts (+ the P1200 escape pool; escaped = its 256-B blocks), after moe_set_input_scales
size_t moe_bytes(const MoeW* w, unsigned* escaped);
void moe_free(MoeW* w);
// One expert's matrices for this rank, device pointers in the checkpoint's layout (e2m1 pairs, lower k in the low
// nibble; e4m3 scales one per 16 k, already decoded from csf by the loader), row strides in bytes:
//   gate / up  [1024 rows (this rank's inter rows)] × 2048 B (4096 k), scales [1024] × 256
//   down       [4096 rows] × 512 B (this rank's 1024 k), scales [4096] × 64
// g_* = weight_scale_2 (fp32). Packed on the stream (device kernel).
using ExpertSrc = expert::ExpertSrc;  // kernels/expert/expert.h
void moe_pack_expert(MoeW* w, int e, const ExpertSrc& src, cudaStream_t s);
// kW4A4: the checkpoint's activation input_scale (host fp32): gate_up_in [288][2] (gate, up), down_in [288]. Reduced
// as upstream on GB10 (FlashInfer CUTLASS): gate/up G1 = 1 / max over experts and gate/up, down G2 = 1 / max over
// experts — one scale each per layer. After the experts are packed (uses their weight_scale_2; P1200: cuts the escape
// pool to its use, fails if it ran full); load time (syncs s).
void moe_set_input_scales(MoeW* w, const float* gate_up_in, const float* down_in, cudaStream_t s);
// router bf16 [288][4096] row-major, e_score_correction_bias fp32 [288] (device)
void moe_set_router(MoeW* w, const bf16* router, const float* bias, cudaStream_t s);

// max_pf_rows: prefill rows per internal pass (workspace: ~65 KB a row; longer calls run in passes of this many rows —
// rows are independent, so the bits do not change); kDec scratch is always reserved (whatever the call kinds).
MoeScratch* moe_scratch(int max_pf_rows, cudaStream_t s);
void moe_scratch_free(MoeScratch* sc);

// x [M][4096] bf16 (row stride ldx elements) → out [M][4096] bf16 (stride ldo) = this rank's partial (+ shared [M][ldo]
// if given). kind kDec needs M ≤ 128; kDecA16 needs kW4A4 experts. ids / wts (optional, tests): [M][8] slot order.
// Graph-capturable.
void moe_forward(const MoeW* w, MoeScratch* sc, Kind kind, const bf16* x, int ldx, int M, bf16* out, int ldo,
                 const bf16* shared, int* ids, float* wts, cudaStream_t s);
// P2609 moe_route_first (kDec, M ≤ 128): moe_forward's persistent launch as two — moe_route = the router items, the
// routing tail and the plan (also x's rows for the gate/up items: NVFP4 / fragment order), moe_experts = the gate/up
// and down items with the combine — on the same scratch and stream, moe_route first; other kernels may run between
// them (the shared expert: its weights stream while the routing's latency chain runs, and the expert weights start at
// moe_experts' entry instead of after the plan). The same items on the same operands in both forms: same bits.
// a16: kDecA16's form (P4004, M ≤ 128; both calls of a pair the same).
void moe_route(const MoeW* w, MoeScratch* sc, const bf16* x, int ldx, int M, int* ids, float* wts, cudaStream_t s,
               bool a16 = false);
void moe_experts(const MoeW* w, MoeScratch* sc, int M, bf16* out, int ldo, const bf16* shared, cudaStream_t s,
                 bool a16 = false);

// Tests: fp32 router logits [M][288] of the last call on sc (device, valid until the next call), distinct experts.
const float* moe_last_logits(const MoeScratch* sc);
int moe_last_distinct(const MoeScratch* sc, cudaStream_t s);
// Tests: the last kDec call's phases, µs from its start: logits of rows 0…31, tail item 0 started, tail item 0 routed,
// tail items done, plan ready, last gate/up item done, last warp out.
void moe_last_phases(const MoeScratch* sc, double us[7], cudaStream_t s);
// Tests: one kPrefill call (M ≤ max_pf_rows) timed per stage with events: ms = routing (router … place), gate/up,
// down + combine, and the router GEMM alone (part of ms[0]).
void moe_prefill_prof(const MoeW* w, MoeScratch* sc, const bf16* x, int M, bf16* out, float ms[4], cudaStream_t s);

// Tests: fill the prefill h scratch (NVFP4 codes / scales) with 0xFF (e4m3 NaN scales): h a call does not write fails
void moe_poison(const MoeScratch* sc, cudaStream_t s);
// Tests: the NVFP4 activation rows of the last kW4A4 call (device: codes [M][2048], scales [M][256])
void moe_last_xq(const MoeScratch* sc, const uint8_t** xq, const uint8_t** xs);
// Tests: one warp's mma kind::mxf4nvf4 m16n8k64 on raw registers (device): regs [32 lanes][a0 a1 a2 a3 b0 b1 sfa sfb],
// d [32 lanes][4] fp32.
void moe_probe_a4(const uint32_t* regs, float* d, cudaStream_t s);

}  // namespace glm53f::moe
