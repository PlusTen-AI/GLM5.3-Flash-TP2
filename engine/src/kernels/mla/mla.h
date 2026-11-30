// mla.h — the sparse MLA attention core of GLM-5.3-Flash's DSA layers (3, 7, …, 43 and the MTP layer) on this rank's
// 32 heads (TP2 head split). Reference (zai): upstream vLLM main @1b9e16f vllm/models/glm5next/common/attention.py
// (Glm5NextMLAAttention → MultiHeadLatentAttentionWrapper, the absorbed MQA path) and nvidia/specialized_decode/
// dsa_attention.py (DsaAttentionStage: absorb bmm → sparse MLA → W_UV bmm). Not here: q_a / q_b / kv_a / o
// projections, the q_a / kv_a norms, the indexer (its token list is this family's input).
//
// Per DSA layer and step (rows m = this step's tokens; h < 32 this rank's heads; kv_b = this rank's kv_b_proj rows
// [512h … 512h + 511] of heads 32·rank + h, bf16 [16384][512] in the checkpoint's own layout, no copy):
//   mla_absorb  q_lat[m][h][n] = bf16( Σ_k q[m][256h + k] · kv_b[512h + k][n] )           k < 256 (nope), n < 512
//   mla_attn    o_lat[m][h]    = bf16( Σ_j p_j · c_j ),  p = softmax_j(q_lat[m][h] · c_j / 16)  j ∈ the row's list
//   mla_vup     o[m][256h + v] = bf16( Σ_n o_lat[m][h][n] · kv_b[512h + 256 + v][n] )      v < 256 (→ o_proj input)
// c_j = the cache row (512 bf16, kv_a_layernorm output) of token j. NoPE (qk_rope_head_dim 0): the score is the latent
// dot product alone; scale = (256 + 0)^-0.5 = 1/16 (no yarn: rope_parameters null).
//
// Rounding points (reference): W_UK / W_UV as bf16 bmms (exact products, fp32 sums, bf16 out: cuBLAS / zai's
// head_gemv differ only in summation order) → bf16 q_lat; scale = qk_head_dim^-½ = 1/16; o_lat bf16 into W_UV; no LSE
// (no DCP). Inside the attention (the reference's kernel is TRTLLM-Gen, not in the tree): scores fp32, scaled into
// base 2 (s·(log2 e / 16), one fp32 constant), online softmax with exp2 (ex2.approx.ftz), fp32 max / sum of the
// unrounded p, P rounded to bf16 for the P·V MMA, fp32 sums, o / l → bf16 — the standard flash form. KV cache and
// query bf16: the reference's FP8 KV cache + static FP8 query quant is an approximation, left out.
//
// The list (indexer output: kernels/indexer/indexer.h idx_merge; reference expand_pools_and_append_tail in
// glm5next/nvidia/ops/kpool_compress.py; sequences ≤ 2048 tokens: every causal token): [M][ld] int32 request-relative
// token positions (row stride ld ≤ kMlaLd = the indexer's kIdxLd 2056), −1 = none, and cnt [M] (entries ≥ cnt are not
// read; null: −1 padding only): up to 512 selected pools × 4 tokens (complete pools only, ascending), then up to 3 tail
// tokens (the open pool, up to and including the row's own token) — at most kMlaList = index_topk + index_kpool − 1 =
// 2051 valid entries. Entries are taken in list order (−1 skipped) — the order is part of the bits.
//
// Bits (docs/ladder.md): one entry per step kind, the caller's flag; M picks the schedule only inside a kind.
//   kDec (decode / verify, any M): the list cut into chunks of kMlaChunk entries by list index; a chunk's valid
//     entries in list order in tiles of 32 keys, an online softmax per tile from a fresh state at the chunk start:
//       s2 = (Σ_{dims 0…255} + Σ_{dims 256…511}) · C       (two m16n8k16 chains of 16 k16 steps from +0, C = log2 e / 16)
//       mn = max(m, max_tile s2);  p = 2^(s2 − mn);  f = 2^(m − mn)
//       l = l·f + Σ_tile p   (lane sums ((p_j + p_j+16) + (p_j+8 + p_j+24)), then xor 4, 2, 1);  m = mn
//       o = o·f + bf16(p)·V  (two k16 MMAs in key order)
//     chunk partials (m, l, o) folded left in chunk order from the empty state, empty chunks skipped:
//       fold(A, B): m = max(mA, mB); a = 2^(mA − m), b = 2^(mB − m); l = lA·a + lB·b; o = oA·a + oB·b  (A empty → B)
//     o_lat = bf16(o / l)  (no keys: 0). A row's bits never depend on M, on the other rows or on the schedule:
//       M ≤ 23: a row's 32-head CTA cut into G = ⌊48 / M⌋ (≤ chunks) pieces of consecutive chunks, piece 0 folding as
//               it goes, the others storing chunk partials, a PDL fold kernel continuing the left fold (HY4 P561/P290)
//       M ≥ 24: one CTA per row folding as it goes (G = 1; HY4 P280).
//   kPrefill (prompt chunks): the row's valid entries in list order in tiles of 16 keys, one online softmax over the
//     whole row (no chunks, no fold; HY4 P520), P rounded against the tile's own max:
//       s2 = ((Σ_q0 + Σ_q1) + (Σ_q2 + Σ_q3)) · C            (four chains of 8 k16 steps over dims quarters)
//       mt = max_tile s2; mn = max(m, mt); ref = mt, or mn when m − mt > 64;  p = 2^(s2 − ref)
//       l = l·2^(m − mn) + (Σ_tile p)·2^(ref − mn);  m = mn;  o = o·2^(ref' − ref) + bf16(p)·V  (ref' previous tile's)
//     o_lat = bf16(o · (2^(ref − m) / l)). Deterministic and chunk-size invariant (a row's chain is its own); checked
//     against the reference, not against kDec's bits.
// W_UK / W_UV: one m16n8k16 chain over k (k16 steps ascending from +0) per output element in every regime: the same
// bits for any M, tile or kind.
//
// Schedules (docs/ladder.md, peers' final forms): every launch a programmatic dependent (griddepcontrol: dependents
// launched early, weights requested before the wait); W_UK / W_UV: a CTA per (head, 64 | 32 columns) holding its whole
// k slab in shared memory (all loads in flight), the rows in 16-row sub-tiles double buffered — the weights read from
// DRAM once at any M ≤ 128 (kDec: one row block a CTA), 128-row blocks for prefill; attention kDec: 32 heads a CTA as
// two 16-head groups taking turns on the tensor cores (G0 QK, G1 QK, G0 P·V, G1 P·V; named barriers), tile loads by
// cp.async + mbarrier two tiles ahead; kPrefill: the same two groups + a producer warp bringing key rows by TMA bulk
// copies (L2 evict_last) into 4 tile buffers. Long context (128K–1M keys): a row reads ≤ 2051 keys at any context, so
// the kernels are the same; only the gather locality changes (no score buffers, no long rows to ticket).
//
// Day-1 checklist (docs/ladder.md):
//   Family: sparse MLA (absorb · attention · v-up)  Format: bf16 (kv_b_proj bf16, cache bf16)
//   Regimes: decode ≤16 | mid 17–128 | prefill >128 | long ctx (keys 128K–1M)
//   - One entry per regime with a step-kind flag from the model (dec / prefill); M picks tiles only inside a kind.  ✓
//   - Floor per regime (bytes, FLOPs); stop within 20–25 %.                                    (engine/tests/test_mla.py)
//   - Bits: decode + mid = base chains and fold order (rows alone == batched); prefill owns its order (ref gate). ✓
//   - v1 hooks: PDL entry, deep loads (whole slab / two tiles in flight), widest lane load (16 B), fixed fold (PDL
//     finish kernel, workspace reserved always), graph-capturable (no host sync, device-indexed), side-stream safe.  ✓
//   - Mid: weights from DRAM once across row tiles.                                                                ✓
//   - Prefill: one CTA per (row, all heads), two head groups taking turns, producer warp, 4-buffer ring.           ✓
//   - Long ctx: no full score buffers; per-row work bounded (≤ 2051 keys).                                         ✓
//   - Tests: correctness vs torch, rows alone == batched, prefill chunk split (engine/tests/test_mla.py).
#pragma once
#include "core/common.h"

namespace glm53f {

// ---- shape constants (config.json: num_attention_heads 64 / TP2, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim 0,
// v_head_dim, index_topk + index_kpool − 1) ----
constexpr int kMlaHeads = 32;    // heads per rank
constexpr int kMlaLat = 512;     // latent (kv_lora_rank): q_lat / cache row / o_lat width
constexpr int kMlaNope = 256;    // q_nope per head (= qk_head_dim: NoPE)
constexpr int kMlaV = 256;       // v per head
constexpr int kMlaList = 2051;   // most valid entries a row (512 pools × 4 + 3 tail tokens)
constexpr int kMlaLd = 2056;     // longest list row (the indexer's kIdxLd: 16-byte rows)
constexpr int kMlaChunk = 128;   // kDec: list entries a chunk (part of the bits)
constexpr int kMlaMaxDecRows = 128;  // kDec rows a call (verify of up to 16 sequences × 8)

enum MlaKind : int { kMlaDec = 0, kMlaPrefill = 1 };

// The layer's latent cache: rows of kMlaLat bf16. Token t of slot s is at row
//   table ? (table[s·ld_table + (t >> page_shift)] << page_shift) | (t & (2^page_shift − 1))   (a page table)
//         : s·slot_rows + t                                                                    (contiguous)
struct MlaCache {
  bf16* kv = nullptr;
  const int* table = nullptr;
  int ld_table = 0;
  int page_shift = 0;
  long slot_rows = 0;
};

// q [M][ldq] bf16 (q_b_proj output; head h at cols 256h …) → q_lat [M][32][512] bf16. kvb: this rank's kv_b_proj.
void mla_absorb(const bf16* q, long ldq, const bf16* kvb, int M, bf16* q_lat, MlaKind kind, cudaStream_t s);

// Workspace bytes of mla_attn (any M, any kind; one per concurrent stream). Zero it once when allocated (not needed by
// the kernels — every slot read is written in the same call — but keeps poisoning tests meaningful).
size_t mla_ws_bytes();

// q_lat [M][32][512], list [M][ld] (ld ≤ kMlaLd) + cnt [M] (or null), slot [M] (the row's sequence slot) → o_lat
// [M][32][512] bf16 and / or o32 (the same, fp32 before rounding; tests). kDec requires M ≤ kMlaMaxDecRows.
void mla_attn(const bf16* q_lat, const int* list, int ld, const int* cnt, const int* slot, int M, MlaCache c,
              bf16* o_lat, float* o32, void* ws, MlaKind kind, cudaStream_t s);

// o_lat [M][32][512] → o [M][ldo] bf16 (head h at cols 256h …; ldo ≥ 8192)
void mla_vup(const bf16* o_lat, const bf16* kvb, int M, bf16* o, long ldo, MlaKind kind, cudaStream_t s);

// The step's cache rows: kvn [M][ldk] bf16 (kv_a_layernorm output, cols 0…511) → token pos[m] of slot[m]
void mla_kv_store(const bf16* kvn, long ldk, const int* slot, const int* pos, int M, MlaCache c, cudaStream_t s);

}  // namespace glm53f
