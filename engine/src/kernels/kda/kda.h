// kda.h — KDA core (Kimi Delta Attention, bounded gate) of one linear-attention layer on this rank: 32 heads × 128.
// Inputs are the layer's projections (kernels/gemm, W8A16 MXFP8 / bf16): q|k|v pre-conv, raw β logits, the raw forget
// gate g = f_b_proj(f_a_proj(x)) and the output gate z = g_b_proj(g_a_proj(x)); the output is core [M, 4096] bf16, the
// o_proj input. The 34 KDA layers are all layers but 3, 7, …, 43.
//
// ---- official math (behaviour reference: zai's upstream vLLM main @1b9e16f, vllm/models/glm5next/common/kda.py —
// on GB10 decode = causal_conv1d_update + Triton fused_recurrent_kda (nvidia/ops/third_party/kda/fused_recurrent.py,
// COMPUTE_GATE / SIGMOID_BETA / l2norm in kernel; FlashInfer decode is SM10x-only) then FusedRMSNormGated(sigmoid,
// eps 1e-5); prefill = causal_conv1d_fn + FlashKDA (auto on major 12; the in-tree alternative is FLA
// chunk_kda_with_fused_gate, chunk 64). The formulas, the fp32 state and what is computed follow it; the rounding
// placement is ours (deterministic, batch-invariant, never below upstream's precision). Checked against upstream:
// gate lb/(1+exp(−A·(g+b))) ≡ lb·sigmoid(·), β sigmoid fp32, l2norm x/sqrt(Σx²+1e-6) ≡ x·rsqrt(·), conv fp32 taps + silu
// → bf16, o bf16 before the norm, norm x·(1/sqrt(mean+eps))·w·sigmoid(z), S fp32 / conv state bf16 — same math.
// Prefill tile form below = FlashKDA's chunk-16 WY form (the b12x kda_prefill chunk mirror spells out its rounding
// points); FLA chunk 64 rounds more (bf16 l2norm output, bf16 w / u / per-chunk h). Per token t, head h, d = 128, all
// math fp32 unless noted:
//   conv     c[t] = Σ_{j<4} x[t−3+j]·w[j] (x bf16 pre-conv, w fp32 = checkpoint bf16 exact; fma chain j = 0…3, no bias),
//            y = bf16(c / (1 + exp(−c)))  (silu, rounded to bf16 like the official conv output) — for q, k, v channels
//   l2norm   q̂ = q·rsqrt(Σq² + 1e-6), k̂ = k·rsqrt(Σk² + 1e-6) (from the bf16 conv outputs); q̂ ·= 128^-½
//   gate     a = −5 · sigmoid(exp(A_log[h]) · (g[t][c] + dt_bias[h][c]))   per key channel c (lower bound −5)
//            g2 = a · log2(e); decay e^a = exp2(g2)
//   β        β = sigmoid(b[t][h]) fp32 (no bf16 rounding)
//   recurrence (decode, state S [v][k] fp32, fused_recurrent_kda order):
//            S ·= exp2(g2)[k] (column scale) ; δ = (v − S·k̂)·β ; S += δ ⊗ k̂ ; o = bf16(S·q̂)
//   chunked (prefill, tiles of C = 16 tokens from the call's first row; per tile, cum[t] = Σ_{s≤t} g2[s] in order):
//            λ = exp2(cum[t]), λ⁻ = exp2(−cum[t]), λ_c = exp2(cum[C−1]) fp32, λ_r = exp2(cum[C−1] − cum[t])
//            q̃ = bf16(q̂·λ·128^-½), k̃ = bf16(k̂·λ), k⁻ = bf16(k̂·λ⁻), k_r = bf16(k̂·λ_r)       (one rounding each)
//            L = β_i·(k̃_i·k⁻_j) for j < i (fp32 MMA sums); inv = (I + L)⁻¹ = (I − L)(I + L²)(I + L⁴)(I + L⁸) fp32,
//            used as bf16; M_qk = bf16(q̃_i·k⁻_j) for j ≤ i
//            S̄ = bf16(S) ; v' = bf16((v − k̃·S̄ᵀ)·β) ; u = bf16(inv·v') ; o = bf16(q̃·S̄ᵀ + M_qk·u)
//            S ← S·λ_c[k] + uᵀ·k_r   (fp32 master state; S̄ is only the MMA operand)
//            rows past the sequence end inside the last tile: g2 = 0, q̂ = k̂ = 0, β = 0
//   out norm r = rsqrt(Σo²/128 + 1e-5) over the head's 128 v (o bf16 → fp32); core = bf16(((o·r)·w_n)·sigmoid(z))
// Not bit-matched to the official kernels (their reduction orders and exp/rsqrt approximations are their own); checked
// against a torch fp32 form of the same math (tests/test_kda.py) and later by the reference gate.
// Our rounding choices where the official leaves them to the compiler: exp / sigmoid via ex2.approx (as Triton and
// FlashKDA lower them), rsqrt.approx, divisions IEEE; exp(A_log) once at upload (fp32).
//
// ---- regimes (step-kind flag from the model; M only picks tiles inside a kind) --------------------------------------
//   dec      decode ≤ 16 rows and mid 17–128 rows (B sequences × ≤ 16 rows): recurrent form, one CTA pair (cluster) per
//            (head, sequence), each CTA 64 v rows of S in registers. A row's bits never depend on B or on the other
//            sequences (each sequence's CTAs read only its rows): rows alone == batched, bitwise.
//            Plain (kda_forward): S read + written. Verify (kda_verify, the base form = Qwen Plus P005/P020 all-on):
//            S read, rows recorded (e^g, δ, k̂, pre-conv x), S not written; the next verify of the sequence first
//            replays its kept (pending) rows into S in registers (S read once + written once a round).
//            kda_commit applies pending rows without a new verify (= flush; before prefill, snapshot, plain steps).
//            verify + commit(n) == plain on those n rows: S, conv state and core bitwise.
//   prefill  chunked form, one CTA per (head, sequence), tiles of 16 in order, S in MMA accumulator registers (8 warps ×
//            16 v rows). Deterministic; chunk-size invariant for calls split at multiples of 16 rows of the sequence
//            (the state passes in fp32, the conv tail as the raw bf16 rows): bitwise equal to one call.
//            Bits differ from dec (other form) — the reference gate owns them. P660 / P661: the same values from a
//            warp-specialized kernel (16 warps: 8 on the chain, 8 a tile ahead on the prepare and the norm); P662: the
//            prep warps only on conv / gate / l2 sums and the operands, the chain warps also on L, M_qk, the inverse
//            and the norm.
//   long ctx n/a (state is fixed size; prefill cost is linear in T).
//
// ---- day-1 checklist (docs/ladder.md) -------------------------------------------------------------------------------
// Family: KDA core  Format: bf16 activations, fp32 state  Regimes: dec ≤16 | mid 17–128 (same kernel) | prefill >128
// - Entry per regime with a step-kind flag: kda_forward(KdaKind::dec / prefill, …), kda_verify (dec only).
// - Floor: dec = S bytes (2 MiB read + 2 MiB write per sequence-layer) + rows' inputs; prefill = inputs + core bytes
//   (≈ 48 KiB a token per layer) or MMA FLOPs (~0.85 MFLOP a 16-token tile per head); tests/test_kda.py prints both.
// - Bits: dec + mid one chain (rows alone == batched); prefill owns its order (tile 16), checked vs torch.
// - v1 hooks: PDL entry (launch_dependents + weights requested before griddepcontrol.wait, inputs after) on every
//   kernel, graph-capturable (device-indexed states / rows, no host sync), side-stream safe (no global scratch).
// - Mid: S is per sequence (no shared weights to re-read): the decode kernel is the mid kernel.
// - Prefill: one launch (conv + prepare + chain + norm), cp.async prefetch of the next tile's inputs; producer /
//   consumer warp split (P005-like) is the next rung.
// - Tests: correctness vs torch, batch invariance, chunk split, snapshot → restore; ms per regime vs floor.
#pragma once
#include "core/common.h"

namespace glm53f {

class Weights;

// ---- shape constants (per rank, TP = 2; config.json linear_attn_config) -------------------------------------------
constexpr int kKdaH = 32;                // heads (64 / 2)
constexpr int kKdaD = 128;               // q / k / v head dim
constexpr int kKdaP = kKdaH * kKdaD;     // 4096: width of q, k, v, g, z and core rows
constexpr int kKdaQKV = 3 * kKdaP;       // 12288 pre-conv channels q | k | v
constexpr int kKdaConv = 4;              // short conv kernel
constexpr float kKdaLowerBound = -5.f;   // gate_lower_bound
constexpr float kKdaNormEps = 1e-5f;     // o_norm eps (FusedRMSNormGated default)
constexpr float kKdaL2Eps = 1e-6f;       // q / k l2norm eps
constexpr int kKdaTile = 16;             // prefill tile (FlashKDA chunk)
constexpr int kKdaRecRows = 16;          // rows of one sequence in one verify call (last token + up to 15 drafts)

struct KdaW {
  const float* conv_w = nullptr;   // [12288][4] q | k | v channels of this rank (fp32 = bf16 checkpoint values)
  const float* expA = nullptr;     // [32] exp(A_log) (fp32)
  const float* dt_bias = nullptr;  // [32][128]
  const bf16* norm_w = nullptr;    // [128] o_norm.weight
};
// Reads layer `layer`'s self_attn.{q,k,v}_conv1d.weight, A_log, dt_bias, o_norm.weight (this rank's slice) into one
// device block. The projections are the caller's (kernels/gemm).
KdaW kda_upload(const Weights& W, int layer);

// Rows m < M (sequence b = rows seq_start[b] … seq_start[b+1]−1, in order). Row strides in elements; every base and
// stride·2 bytes 16-B aligned (cp.async). beta may be a column view of the fused projection output.
struct KdaIn {
  const bf16* qkv = nullptr;  long ld_qkv = kKdaQKV;  // [M][≥12288] q | k | v before the conv
  const bf16* beta = nullptr; long ld_beta = kKdaH;   // [M][≥32] raw β logits (head h at column h)
  const bf16* g = nullptr;    long ld_g = kKdaP;      // [M][≥4096] raw forget gate (f_b_proj output)
  const bf16* z = nullptr;    long ld_z = kKdaP;      // [M][≥4096] output gate (g_b_proj output)
};

// ---- per-sequence state: one fixed blob per (sequence, layer) ------------------------------------------------------
// S [32][128 (v)][128 (k)] fp32 | conv [3][12288] bf16 (the last 3 pre-conv rows, oldest first). A new sequence starts
// from a zeroed blob (kda_clear). The blob is the prefix-checkpoint unit: snapshot / restore copy whole blobs
// (kda_copy_states) — after kda_commit of any pending verify rows.
struct KdaState {
  float* S = nullptr;
  bf16* conv = nullptr;
};
size_t kda_state_bytes();            // 2,097,152 + 73,728 = 2,170,880 B (16-B multiple)
KdaState kda_state_at(void* blob);   // carve S | conv out of one blob (host only)
// dst[i] ← src[i] for i < n whole blobs (device pointer arrays [n]); one launch, graph-capturable. Snapshot: src = live
// states, dst = checkpoint blobs; restore: the reverse. Blobs must not overlap.
void kda_copy_states(void* const* dst, const void* const* src, int n, cudaStream_t s);
void kda_clear(void* const* blobs, int n, cudaStream_t s);  // zero n blobs (new sequences)

enum class KdaKind : int { dec = 0, prefill = 1 };

// One layer, all sequences: core [M][4096] (row stride 4096). states [B] device array (sequence b's blob of this
// layer), seq_start [B+1] device. dec: recurrent (any rows per sequence, ≤ 16 a call recommended); prefill: chunked.
// o_tap: if not null, [M][4096] bf16 delta-rule output before the norm (reference gate: core_attn_out).
void kda_forward(KdaKind kind, const KdaW& w, const KdaIn& in, bf16* core, KdaState* const* states,
                 const int* seq_start, int B, int M, cudaStream_t s, bf16* o_tap = nullptr);

// ---- speculative verify (dec kind): record the rows, keep the first n of them later --------------------------------
// The update S ← fma(δ, k̂, S·e^g) is elementwise once δ is known, so the state after any prefix of the rows is
// rebuilt from (e^g, δ, k̂) with the kernel's two roundings in its order (S·e^g, then the fma): bit for bit.
// Record of one sequence, one layer: kKdaRecRows row records of kda_rec_row_bytes() each, row t = the t-th row of the
// sequence in the last verify call (core/cache.h record mode: state_kind(…, rec_bytes = kda_rec_row_bytes(),
// rec_rows = kKdaRecRows), RecView::at(s, 0) is the base). One row record: e^g [32][128] f32 (per head, key channel) |
// δ [32][128] f32 (per head, v row) | k̂ [32][128] f32 (l2-normalised, as used in the update) | x [12288] bf16 (pre-conv
// q|k|v row, for the conv state). The pointers below are row 0's fields; row t is kda_rec_row_bytes() further.
struct KdaRec {
  float* eg = nullptr;
  float* dl = nullptr;
  float* k = nullptr;
  bf16* x = nullptr;
};
constexpr size_t kKdaRecRowBytes = 3 * size_t(kKdaP) * 4 + size_t(kKdaQKV) * 2;  // 73,728 B
inline size_t kda_rec_row_bytes() { return kKdaRecRowBytes; }
size_t kda_rec_bytes();           // kKdaRecRows rows = 1,179,648 B (34 layers: 38.25 MiB a slot)
KdaRec kda_rec_at(void* base);    // host only, no allocation

// Verify step: per sequence b, first the pending rows 0 … npend[b]−1 of *pend[b] are applied (S replay + conv shift,
// committed S and conv state written back; npend[b] ≤ 0: none, nothing written), then the new rows run on that state:
// core rows written exactly as kda_forward(dec) would, rows recorded into *recs[b], S / conv state not advanced by
// them (they become the next pending rows). Every sequence ≤ kKdaRecRows rows (more fails on the host / traps).
// recs and pend may be the same records (in place) or alternate (double-buffered).
void kda_verify(const KdaW& w, const KdaIn& in, bf16* core, KdaState* const* states, KdaRec* const* recs,
                KdaRec* const* pend, const int* npend, const int* seq_start, int B, int M, cudaStream_t s);
// Apply pending rows without a new verify (all layers in one launch): pair p = l·B + b advances *states[p] by the first
// n[b] rows of *recs[p]. states, recs [L·B], n [B] device; n[b] ≤ 0: unchanged.
void kda_commit(KdaState* const* states, KdaRec* const* recs, const int* n, int L, int B, cudaStream_t s);

}  // namespace glm53f
