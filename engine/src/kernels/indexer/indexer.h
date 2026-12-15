// indexer.h — GLM-5.3-Flash DSA indexer (the 11 DSA layers' token selector) with the TP2 position split.
// Behaviour follows zai's code, upstream vLLM main @1b9e16f vllm/models/glm5next/: common/attention.py (Indexer),
// nvidia/sparse_indexer.py (DeepGEMM fp8 MQA logits → top-512 pools → expand + tail), nvidia/ops/kpool_compress.py
// (Triton: FWHT + e4m3 quantization, softmax pooling). Where upstream's Triton shows a rounding point the same
// operation is used (Triton 3.7 lowering read from its PTX: `/` = div.full.f32, tl.exp = ex2.approx.f32(x · log2e),
// `acc += a * b` = fma.rn, tl.log2 = libdevice log2f, fp32 → e4m3 = cvt.rn.satfinite), so pooled keys and query rows
// are bit-identical to upstream's kernels; where its order is not observable (cuBLAS fp32 GEMM, torch layer_norm,
// DeepGEMM's head sum, the top-k's choice among exact ties and its output order) the order is fixed here and written
// next to the kernel. Every row's result is the same chain of operations for any M, batch, or path (decode / prefill).
//
// Config (text_config): index_n_heads 32, index_head_dim 128, index_kpool 4, index_topk 2048 (tokens = 512 pools),
// index_kpool_always_select_tail, qk_rope_head_dim 0 → the indexer has NO rope (indexer_rope_interleave is moot).
//
// One DSA layer, one step (both ranks run every call; pooling, scoring and the local selection are position-split):
//   wq_b / wk / gate   (not here: bf16 linears, kernels/gemm) q [M,32,128] bf16 = wq_b(q_lora); kraw [M,128] bf16 =
//                      wk(x); gate [M,128] bf16 = index_kpool_compress_gate(x)  (all replicated, bf16 out)
//   idx_weights        w [M,32] fp32 = fp32(x) · fp32(weights_proj)ᵀ — official F.linear in fp32; order fixed here:
//                      per output Σ_{s<32} (FMA chain over k ∈ [128s, 128s+128) from 0), segment sums added in order
//   idx_query          per (row, head): y = bf16(H128(fp32 q) · 128^-½) (natural-order butterflies, strides 1 … 64,
//                      lower a + b, upper a − b), s = 2^ceil(log2(max(amax(y), 1e-4) · fp32(1/448))),
//                      q8 = e4m3(clamp(div.full(y, s), ±448)); wq = (w · s) · 1/64   (1/64 = (128 · 32)^-½)
//   idx_kpool          kn = bf16(LayerNorm(fp32 kraw; k_norm w, b; eps 1e-6)) (order fixed: two-pass, see kernel);
//                      each group g (tokens 4g … 4g+3) completed in this step and owned by this rank, per channel:
//                      a_s = gate_s + ape_s (fp32), m = max a_s, e_s = ex2(fmul(a_s − m, log2e)), num = fma chain,
//                      den = Σ e_s, v = div.full(num, den) → RFQ: y = bf16(H128(fp32 bf16(v)) · 128^-½),
//                      the same s / e4m3 as the query → 128 B + fp32 s in the pool page. Then the step's last ≤ 16
//                      (kn, gate) rows go to the ring (open groups take their earlier members from it).
//   idx_select         L_g = s_g · Σ_h wq_h · relu(q8_h · k8_g) for this rank's groups g < (p+1)/4 (row at position
//                      p): per head an e4m3 MMA chain over the dims [0,32) [32,64) [64,96) [96,128) (the blocks and
//                      in-block lane map of the GB10 b12x indexer), fp32 from 0; terms w_h·relu(d_h) rounded; tree per 16-head half j:
//                      P_t = (e(2t) + e(2t+1)), e(h) = w_h·r_h + w_{h+8}·r_{h+8} (heads 16j + …), T_j = (P0+P1)+(P2+P3);
//                      L = (T0 + T1) · s_g (a fixed tree; logits fp32 as upstream's default). This rank's top min(512, local) by the unique
//                      key (okey(L) desc, g asc; −0 ranks as +0) → cand [M][512], sorted by g, unused {0, INT_MAX}.
//   (exchange)         cand of both ranks all-gathered ([nrank][M][512], rank order, 4 KiB a row and rank)
//   idx_merge          the global top min(512, U) by the same key (U = (p+1)/4 complete pools) → idx [M][kIdxLd]
//                      int32 tokens: 4g … 4g+3 of the selected pools ascending, then the tail 4U … p (the incomplete
//                      pool, always selected), then −1; cnt [M] = 4·min(512, U) + (p + 1 − 4U). Identical on both
//                      ranks. U ≤ 512: every token 0 … p (no score needed: rows that short are skipped by select).
// Upstream vs here (selection-level only): upstream's top-k kernels leave exact ties and the output order open (atomics);
// here ties go to the lower pool and lists are sorted (the torch references' `argsort(stable=True)` rule). The token
// list is ascending. Upstream's short-sequence shortcut (seq ≤ 2048 tokens: every token) gives the same lists.
// Position split: pool g lives on rank (g >> 6) % nrank at local index ((g >> 6) / nrank) · 64 + (g & 63) (64-pool
// pages = 256 tokens alternate); nrank = 1: one rank holds everything. The ring is replicated (both ranks keep it).
// Variants (patches.def 2108–2111, same lists): P2108 decode-kind score tiles with staged queries and P2109 the decode-kind
// selection from order keys (both at ≥ 12288 local pools), P2110 the sampled path scoring no pool twice, P2111 the 2-rank
// merge above 64 rows; P2112 P2109's first-level counts taken in the score pass, P2113 the sampled path's T0 / candidate
// selection by P2109's prefix levels (patches.def 2112–2113), P2122 the P2112 score pass without bulk copies; the
// selection kernels (dense path, P2109 / P2112 k_dsel, P2111, P2113, the merge) are the common kernels/idxsel's with
// IdxRule, and so are the score kernels (kernels/idxsel/score.cuh: k_score, P2108, P2112 with P2122 — one
// implementation with GLM-5.3's) and the head-weight GEMV (score.cuh k_hw / k_hw_dec at hidden 4096);
// P380 (dec_pdl) launches every kernel here as a programmatic dependent at M ≤ 64.
// Byte order: q8 rows and pooled keys are stored in MMA order — byte P = 32t + 8kk + 4h + i holds dim
// D = 32kk + 16h + 2t + {0,1,8,9}[i] — so one 32-byte load a lane feeds the 4 k-steps with b12x's dim blocks.
//
// Day-1 checklist (docs/ladder.md):
//   Family: indexer  Format: e4m3 q8 · e4m3 pooled keys + fp32 scale (official)  Regimes: decode ≤16 | mid 17–128 |
//   prefill >128 | long ctx (keys 128K–1M)
//   - One entry per regime with a step-kind flag (idx_select's `prefill`); M picks tiles only inside a kind.
//   - Floor per regime: bytes = this rank's pools × 132 B (+ q8 / wq / lists), FLOPs = rows × pools × 32 × 128 × 2
//     (e4m3 mma.sync, 204 TFLOPS measured on GB10 by HY4); stop within 20–25 %.
//   - Bits: one score chain for every path (dense / sampled bound), exact selection → identical lists whatever M,
//     batch, chunking or kind.
//   - v1 hooks: PDL entry (template PDL: launch_dependents + wait first), widest lane load (32 B a lane of keys and
//     queries, MMA order at write time), graph-capturable (no host sync; device seqs), side-stream safe (inputs only).
//   - Mid: CTA = 256 pools × ≤ 64 rows of one sequence (keys from DRAM once per row tile); more CTAs as sequences add.
//   - Prefill: keys as the MMA A side in registers, query row as B; sampled exact lower bound, no full score matrix.
//   - Long ctx: 32-bit counts everywhere; candidate room for every pool (passes of rows by workspace).
//   - Tests: rows alone == batched, chunk split, exactness vs torch / the official Triton kernels.
#pragma once
#include <climits>

#include "core/common.h"
#include "kernels/idxsel/idxsel.h"

namespace glm53f {

// ---- shape constants (config.json; generalised: heads a multiple of 16, dim 128, pool 4) ----------------------------
constexpr int kIdxHid = 4096;                    // hidden_size (x of idx_weights)
constexpr int kIdxHeads = 32;                    // index_n_heads
constexpr int kIdxDim = 128;                     // index_head_dim
constexpr int kIdxPool = 4;                      // index_kpool
constexpr int kIdxTopTok = 2048;                 // index_topk (tokens)
constexpr int kIdxTop = kIdxTopTok / kIdxPool;   // 512 pools selected
constexpr int kIdxOut = kIdxTopTok + kIdxPool - 1;  // 2051 tokens a row at most (official _SELECTION_WIDTH)
constexpr int kIdxLd = 2056;                     // idx row stride (int32; 16-byte rows)
constexpr int kIdxList = kIdxTop;                // candidate list entries a row and rank
constexpr int kIdxPagePools = 64;                // pools a cache page (= 256 tokens: the rank interleave unit)
constexpr int kIdxKeyBytes = kIdxDim;            // e4m3 key bytes
constexpr int kIdxPage = kIdxPagePools * (kIdxKeyBytes + 4);  // 8448: 64 × 128 B keys, then 64 fp32 scales
constexpr int kIdxRing = 16;                     // positions kept per sequence (pos mod 16): open pool + spec rows
static_assert(kIdxHeads % 16 == 0 && kIdxDim == 128 && kIdxPool == 4, "kernels assume 16-head halves, dim 128, pool 4");

// One sequence's rows in this step: rows row0 … row0 + n − 1 at positions pos0 … pos0 + n − 1. Its context before the
// step is pos0 tokens. A step with n ≤ 13 may be rolled back (the ring keeps 16 positions).
using IdxSeq = idxsel::Seq;

// One DSA layer's indexer weights (replicated). bf16 as in the checkpoint (layers 3 … 43); the MTP layer's MXFP8
// weights_proj dequantized exactly to bf16 at load (official: get_and_maybe_dequant_weights → fp32).
struct IdxW {
  const bf16* wp = nullptr;    // weights_proj [32][4096]
  const bf16* ln_w = nullptr;  // k_norm.weight [128]
  const bf16* ln_b = nullptr;  // k_norm.bias [128]
  const bf16* ape = nullptr;   // index_kpool_compress_ape [4][128]
};

// This rank's indexer cache of one DSA layer.
struct IdxCache {
  uint8_t* pool = nullptr;  // [slots][slot_pages][kIdxPage] (local pages)
  bf16* ring = nullptr;     // [slots][kIdxRing][2][128]: kn, gate by position mod 16
  long slot_pages = 0;      // local pages per slot
  int rank = 0, nrank = 2;
};

// A candidate: the ordered key of the fp32 score (larger = larger score; −0 as +0) and the global pool index.
using IdxCand = idxsel::Cand;
// The selection rule (kernels/idxsel: idx_select's lists, idx_merge's token lists): the top 512 pools, the open pool
// as the tail (U = (p + 1) / 4), a list's count = its entries before the first unused one, rows with U ≤ 512 every
// token 0 … p (no scores), the count written.
struct IdxRule {
  static constexpr int kTop = kIdxTop, kPool = kIdxPool, kLd = kIdxLd;
  static constexpr bool kOwnTail = false, kCountLast = false, kDense = true, kCount = true;
};
static_assert(kIdxList == idxsel::kList && kIdxPagePools == idxsel::kPage, "kernels/idxsel's list and page");

__host__ __device__ inline int idx_owner(int g, int nrank) { return idxsel::owner(g, nrank); }
__host__ __device__ inline int idx_local(int g, int nrank) { return idxsel::local(g, nrank); }
__host__ __device__ inline int idx_global(int lg, int rank, int nrank) { return idxsel::global(lg, rank, nrank); }
// pools g < U owned by `rank`
__host__ __device__ inline int idx_local_count(int U, int rank, int nrank) {
  return idxsel::local_count(U, rank, nrank);
}
// MMA byte order of a 128-dim row: byte position of dim d, and dim at byte p
__host__ __device__ inline int idx_pos_of(int d) {
  const int kk = d >> 5, h = (d >> 4) & 1, r = d & 15;
  return 32 * ((r & 7) >> 1) + 8 * kk + 4 * h + ((r & 1) | ((r >> 3) << 1));
}
__host__ __device__ inline int idx_dim_of(int p) {
  const int t = p >> 5, kk = (p >> 3) & 3, h = (p >> 2) & 1, i = p & 3;
  return 32 * kk + 16 * h + 2 * t + ((i & 1) | ((i >> 1) << 3));
}

// ---- one step (stream-ordered; device seqs [B]; graph-capturable) ---------------------------------------------------
// x [M,4096] bf16 → w [M,32] fp32
void idx_weights(const bf16* x, int M, const IdxW& w, float* out, cudaStream_t s);
// q [M,32,128] bf16, w [M,32] fp32 → q8 [M,32,128] e4m3 (MMA order), wq [M,32] fp32
void idx_query(const bf16* q, const float* w, int M, uint8_t* q8, float* wq, cudaStream_t s);
// kraw / gate [M,128] bf16 (rows as seqs): pools of this rank completed in the step → cache, then the ring
void idx_kpool(const bf16* kraw, const bf16* gate, const IdxSeq* seqs, int B, int M, const IdxW& w, IdxCache c,
               cudaStream_t s);
// workspace bytes idx_select uses for `rows` rows a pass (it runs passes of what ws_bytes holds; ≥ one row needed)
size_t idx_ws_bytes(int rows, int max_pos, int nrank, bool prefill);
// max_pos ≥ every row's position. prefill = the step kind (dec / verify: false). cand [M][512]: this rank's list.
void idx_select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, bool prefill,
                IdxCache c, IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s);
// cand [nrank][M][512] (rank order) → idx [M][kIdxLd], cnt [M]
void idx_merge(const IdxCand* cand, int nrank, const IdxSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s);

// ---- parts (tests) --------------------------------------------------------------------------------------------------
// fp32 scores of rows r0 … r0 + rows − 1 at local index → L [rows][ldl] (entries ≥ the row's local count unset)
void idx_score(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0, int rows, int max_pos,
               IdxCache c, float* L, int ldl, cudaStream_t s);
int idx_score_ld(int max_pos, int rank, int nrank);
// tests: force the sampled-bound path (1) / the dense path (0) / by kind and size (−1); sample stride (0: by size)
void idx_force_path(int path, int stride);
// tests: P2109's threshold-prefix member cap (0: its default) — small caps exercise the refinement and tie branches
void idx_dsel_cap(int cap);
// tests: P2108 / P2109 from min_pools local pools, P2111 above min_rows rows (−1: the defaults, 12288 / 64)
void idx_test_gates(int min_pools, int min_rows);
// tests: kn [M,128] bf16 = the LayerNorm idx_kpool applies (the same device code)
void idx_knorm(const bf16* kraw, int M, const IdxW& w, bf16* kn, cudaStream_t s);

}  // namespace glm53f
