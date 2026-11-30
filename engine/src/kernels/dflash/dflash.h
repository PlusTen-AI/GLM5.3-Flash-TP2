// dflash.h — the DFlash2 drafter's kernels (model/dflash.cc; upstream vLLM @1b9e16f model_executor/models/
// qwen3_dflash.py + qwen3_dflash2.py, v1/worker/gpu/spec_decode/dflash{,2}/speculator.py). bf16 operands, fp32 math,
// one bf16 rounding per output unless said. Every output row is a fixed chain over its own inputs (and, for the block
// ops, its own sequence's block rows): deterministic and batch-invariant.
// Family: drafter (DFlash2)  Format: bf16  Regimes: block rows (B sequences × R ≤ 16 rows) · context rows (any M).
#pragma once
#include <cstdint>

#include "core/common.h"

namespace glm53f::dfl {

constexpr int kH = 4096;        // hidden_size
constexpr int kHd = 128;        // head_dim
constexpr int kQh = 16;         // q heads a rank (32 / TP2)
constexpr int kKvh = 4;         // kv heads a rank (8 / TP2)
constexpr int kLayers = 5;      // draft layers = aux layers (target_layer_ids 5 14 24 33 42)
constexpr int kWin = 2048;      // sliding_window (non-causal: |q − k| ≤ 2047, FlashAttention's symmetrized (w−1, w−1))
constexpr int kRing = 2176;     // positions a slot's ring holds (≥ kWin − 1 + the longest block 16 + 1)
constexpr int kPosBytes = kKvh * 2 * kHd * 2;  // a ring position: [kv head][k 128 | v 128] bf16 = 2 KiB
constexpr int kGroups = 256;    // conv groups (4096 / conv_group_size 16)
constexpr int kTopK = 16;       // selector_top_k
constexpr int kRank = 256;      // selector_rank
constexpr int kChunk = 64;      // block_attn keys a CTA
constexpr int kMaxChunks = (kWin - 1 + 16 + kChunk - 1) / kChunk + 1;
constexpr int kMaxRows = 16;    // block rows a sequence

// aux (hc_contract of the completed mHC stream entering layer target_layer_id + 1): aux[m][l][h] =
// bf16((R0 + R1 + R2 + R3)[m][h] / 4), fp32 sum in stream order; R [M][4][4096], aux [M][5][4096]; rows [0, n)
void aux_mean(const bf16* R, int n, int l, bf16* aux, cudaStream_t s);

// DFlashGroupedConv (taps 2) of one side: rows in blocks of R (row m at block position m % R; tap 1 reads row m − 1
// within the block), group g = c / 16:
//   y[m][c] = bf16(fma(base[1][c] + d[m][1][g], x[m − 1][c], (base[0][c] + d[m][0][g]) · x[m][c]))   (tap 1: pos ≥ 1)
//   d[m][t][g] = coef[m][side·512 + t·256 + g]; base = the side's [2][4096]; coef [M][1024] bf16 (kernel_projection)
void conv2(const bf16* x, const bf16* coef, int side, const bf16* base, int M, int R, bf16* y, cudaStream_t s);

// per-head RMSNorm (eps 1e-5, fp32 stats, n = bf16(x·r·w)) then neox RoPE (θ = 10000, cos / sin as bf16 of fp32
// cos / sin of fp32(pos)·inv_freq, out = bf16(n1·c − n2·s), bf16(n2·c + n1·s)) in place: rows m < M of x (stride ld
// elements); layer blocks l < nl at x + l·lstride, each with nh heads from head h0, weights w + l·128; pos [M] device
void qk_norm_rope(bf16* x, long ld, int M, int nl, long lstride, int h0, int nh, const bf16* w, const int* pos,
                  cudaStream_t s);

// the ring of one layer: slot s, position p → base + s·stride + (p % kRing)·kPosBytes. Rows m < M: k / v [M][ld]
// (kKvh heads × 128 each, k at k + m·ld, v at v + m·ld) of slot[m] at pos[m] (device [M])
void ring_store(const bf16* k, const bf16* v, long ld, int M, const int* slot, const int* pos, uint8_t* base,
                long long stride, cudaStream_t s);

// block attention, non-causal sliding window: sequence b's R rows (positions p0[b] + j, slot slot[b]), its 16 q heads
// (q + (b·R + j)·ldq, head h at h·128) over the ring's keys k ∈ [max(0, p0[b] + j − 2047), p0[b] + R − 1] (its own
// block's keys included, already stored), GQA head h → kv head h / 4, scale 1/√128, fp32 softmax; o [B·R][16·128] bf16.
// ws: block_attn_ws_bytes(B, R) bytes (partials of kChunk-key chunks, merged in chunk order)
size_t block_attn_ws_bytes(int B, int R);
void block_attn(const bf16* q, long ldq, const int* p0, const int* slot, int B, int R, const uint8_t* base,
                long long stride, float* ws, bf16* o, cudaStream_t s);

// candidates: the two ranks' sorted records (kernels/sample sample_cands: [R][65], top 64 of each vocab half, larger
// logit first, ties to the lower id) — the first 16 of each, gathered as [R][2][16] SparseCand-shaped {id, x} pairs —
// merged into the row's top 16 (same order): ids [R][16], x [R][16]
void cand_pack(const void* rec, int R, void* out16, cudaStream_t s);  // [R][65] → [R][16] (one rank's)
void cand_merge(const void* both, int R, int* ids, float* x, cudaStream_t s);

// selector edges (upstream _dflash2_score_edges_kernel): per sequence b, step t < N, predecessor p, candidate c:
//   S[b][t][p][c] = x[b][t][c] + Σ_r fp32(bf16(pred[q][r]·hp[b][t][r])) · succ[ids[b][t][c]][r]     (fp32)
//   q = anchor[b] (t = 0) or ids[b][t − 1][p]; pred / succ [V][256] bf16, hp [B·N][256] bf16
void edges(const bf16* pred, const bf16* succ, const int* ids, const float* x, const bf16* hp, const int* anchor,
           int B, int N, float* S, cudaStream_t s);

// the walk's q rows of step t: row b of q (+ b·ldq floats) = −inf at the 16 ids written there last time (old [B][16],
// replaced), then S[b][t][prev_b][c] at ids[b][t][c]; prev_b = 0 (t = 0) or the index c of tok[b] in ids[b][t − 1]
// (tok: the draws of step t − 1, device [B])
void walk_row(const float* S, const int* ids, const int* tok, int B, int N, int t, float* q, long ldq, int* old,
              cudaStream_t s);
// a q buffer of n floats set to −inf (first use; walk_row keeps it so)
void fill_ninf(float* q, size_t n, cudaStream_t s);
// SwiGLU rows (misc silu_mul's arithmetic): out[m][i] = bf16(bf16(silu(gu[m][i])) · gu[m][I + i]), gu [M][2I]
void silu_rows(const bf16* gu, int M, int I, bf16* out, cudaStream_t s);

}  // namespace glm53f::dfl
