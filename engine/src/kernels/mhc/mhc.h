// mhc.h — GLM-5.3-Flash manifold-constrained hyper-connections (mHC): pre, post + pre, layer-0 pre, last post + head.
// Reference (zai's code): upstream vLLM main @1b9e16f — vllm/models/glm5next/common/model.py Glm5NextDecoderLayer
// (mHC 577–796, _aux_hidden_state 964), vllm/model_executor/layers/mhc.py (MHCPreOp / MHCPostOp / MHCFusedPostPreOp,
// hc_expand, hc_contract), kernels/mhc/tilelang.py + tilelang_kernels.py (mhc_fused_tilelang, mhc_post_tilelang,
// hc_prenorm_gemm_tilelang, mhc_pre_big_fuse_with_norm_tilelang). On GB10 (SM 12.1) upstream runs TileLang at every M:
// FlashInfer's mega mHC is enabled only for capabilities 10.7 / 10.3 (_MEGA_MHC_MIN_TOKENS), the specialized decode
// (all-reduce + mHC, bf16 GEMV) only on SM90 / SM100-103. Config: hc_mult 4, hc_sinkhorn_iters 20, hc_eps 1e-6,
// rms_norm_eps 1e-5, post mult 2.0 (_MHC_POST_MULT_VALUE, not in the checkpoint). The lil fork @8244d1c4 has the same
// math (its SM12x layer 0 runs b12x run_pre with the stream-summed fn: the same function, other rounding spots).
//
// ---- GLM vs ERNIE (ref/ernie engine/src/kernels/mhc/mhc.h; both from the same vLLM / DeepSeek-V4 mHC ops) ----------
//  1. Mixer RMS factor: GLM rsqrt(Σx²/16384 + rms_eps), rms_eps = rms_norm_eps = 1e-5 (big_fuse: rsqrt(sqrsum / numel
//     + rms_eps)). ERNIE: 1/(sqrt(Σx²/16384) + 1e-6). Layer 0: rsqrt(Σe²/4096 + 1e-5) (= 4Σe²/16384, exact scaling).
//  2. Fused RMSNorm eps 1e-5 (input_layernorm / post_attention_layernorm variance_epsilon); ERNIE 1e-6. hc_eps 1e-6
//     (pre + eps, Sinkhorn eps) and post ×2 as ERNIE.
//  3. fn is BF16 in the checkpoint (hc_{attn,ffn}_fn [24, 16384]); vLLM holds it as fp32 = the same values. Stored here
//     as bf16 (exact; half of ERNIE's 1.57 MB a mixer — the decode floor's main term), widened to fp32 in the FMA.
//     Layer 0's broadcast fn (Σ over the 4 streams, fp32 sums) is not bf16-exact: stored fp32 [4096 × 24].
//  3b. Layer 0: upstream hc_expand (R = [e, e, e, e]) + the ordinary pre over 16384 x_q; here (as ERNIE / b12x) fn
//     summed over the streams applied to e with Σe²/4096 — the same function (Σ_j fn_j·e = (Σ_j fn_j)·e, Σx²/16384 =
//     Σe²/4096), other rounding spots; the fn sums are exact in fp32 for bf16 fn within a 2^14 spread.
//  4. Head: no hc_head mixer. Last layer: post alone, then hc_contract = mean over the 4 streams of the bf16 R'
//     (torch x.mean(dim=1) on bf16: fp32 sum, ×1/4, one bf16 rounding) → model.norm (vLLM rms_norm: n = bf16(x·rs),
//     y = bf16(n·w)). ERNIE: hc_head (its own fn, sigmoid pre, weighted collapse).
//  5. MTP layer (layer 45): no mHC (is_mtp_layer → plain residual, input / post-attention RMSNorm); its input is the
//     target's post-final-norm hidden (head() with the norm weight). Not this family's kernels.
//  6. Rounding point of the mixer input. Official ≤ 32 tokens (mhc_fused_tilelang + big_fuse): mixes and Σx² from the
//     UNROUNDED fp32 r (ERNIE's form, which ERNIE used for every T). Official > 32 tokens: mhc_post_tilelang (bf16 R')
//     then hc_prenorm_gemm over the bf16 R' (fp32 FMA on GB10: no DeepGEMM). Here: Kind::dec (decode + mid, any M) =
//     unrounded r (one rule for every batch: verify of B sequences == each alone); Kind::prefill = bf16 R' (the
//     official > 32 rule; deterministic, the same at every chunk size — prefill rule, gated against the reference).
//     (Upstream keeps this switch: mhc_fused_post_pre_split_config returns None above 32 tokens.)
//  7. Norm weights: some are F32 in the checkpoint (e.g. layers 0 / 3 post_attention_layernorm); vLLM's RMSNorm param
//     is bf16 and the tilelang op casts to bf16 → bf16 RN at upload.
//  8. Same as ERNIE: comb[i][j] = mixes[8 + 4i + j]; softmax along j + eps, colnorm, (iters − 1)× {rownorm, colnorm};
//     post r_j = fma chain over i from post_j·out (vLLM's order); collapse ol = Σ_i pre_i R'_i as an fma chain from
//     pre_0·R'_0, RMS statistic Σol² of the UNROUNDED ol, output bf16((bf16(ol)·rs)·w); layer 0 as 3b.
//  9. Post-all-reduce RMSNorm fold (HY4 P2412 / P2413): GLM has none — the attention / MoE all-reduce output goes straight
//     into hc_fused_post_pre (official forward), so there is no norm to fold; the input-side RMSNorm is already fused in
//     the collapse (as official). The hook slot is the post unit's `out` read (Args::out) — a future per-row prologue
//     goes there.
// Not followed: TF32 mixer GEMMs (b12x / DeepGEMM prefill paths) — not batch-invariant, lower precision; fp32 FMA here.
//
// ---- arithmetic (every kernel; bitwise equal across kernels within a Kind) -------------------------------------------
// R [M, 4, 4096] bf16 (stream-major per row). post fp32 [M, 4], comb fp32 [M, 16] (comb[4i + j]).
// post:   r_j = fma(c[12+j], R_3, fma(c[8+j], R_2, fma(c[4+j], R_1, fma(c[j], R_0, post_j · out))))   fp32
//         R'_j = bf16(r_j) (stored in place)
// x_q (q = 4h + j, h-major): dec: r_j[h] · prefill: bf16(r_j[h]) · pre on stored R: R_j[h] · layer 0: e[h] (q = h)
// chunks c = 0 … 63 of 256 q (h ∈ [64c, 64c + 64), all 4 streams; layer 0: 64 h): partial P_c[n] = sequential fmaf
//   from 0 over the chunk's q in order of fn[n][q]·x_q (n < 24) and x_q·x_q (n = 24); y[n] = P_0[n], y += P_c[n] for
//   c = 1 … 63 in order.  f = rsqrtf(y[24] / D + 1e-5) (D = 16384; layer 0: 4096);  m_n = y[n] · f
// pre_i  = σ(fma(m_i, s0, b_i)) + 1e-6         post_i = σ(fma(m_{4+i}, s1, b_{4+i})) · 2      σ(x) = 1 / (1 + expf(−x))
// comb   = l = fma(m_{8+k}, s2, b_{8+k}); row softmax (max, expf(l − max), sequential sum, IEEE ÷) + 1e-6;
//          colnorm (÷ (((c0 + c1) + c2) + c3 + 1e-6)), then 19× {rownorm, colnorm} (kSinkhorn − 1)
// inp    = per dim: ol = fma(pre_3, R'_3, fma(pre_2, R'_2, fma(pre_1, R'_1, pre_0 · R'_0)))  (R' the stored bf16;
//          layer 0: R'_j = e); thread t of 256 owns dims 16t … 16t + 15: s_t = sequential fmaf(ol, ol) over them;
//          warp butterfly (xor 16, 8, 4, 2, 1), then warp 0's butterfly over the 8 warp sums (lanes ≥ 8 zero);
//          rs = rsqrtf(s / 4096 + 1e-5); inp = bf16((bf16(ol) · rs) · w)
// head:   R'_j as post; h = bf16((((R'_0 + R'_1) + R'_2) + R'_3) · 0.25); with the final norm weight w:
//          s as the collapse's reduction over h², rs = rsqrtf(s / 4096 + 1e-5), y = bf16(bf16(h · rs) · w)
//
// ---- kernels (the common mHC library kernels/mhc/mhc_lib.cuh under GLM's policy below; mhc.cu: the dispatch and the
// head; ERNIE patch the schedule comes from; every one the base's chains and fold order) ------------------------------
// base       one CTA per row (tests: force_base) — the reference schedule
// dec / mid  k_chunk: one CTA a chunk (64 CTAs, 2 an SM, one wave), fn by TMA before griddepcontrol.wait, the rows'
//            residual / post / comb lines prefetched into L2 before it; rows in passes of 16 made right before each
//            pass; chunk partials register-blocked (R rows a warp chain, a fn quad loaded once for its R rows), Σx² on
//            warp 8; then k_rows: one CTA a row, PDL (norm weights and sb before its wait, dependents launched right
//            after it), the 64 partials before the coefficient chain, the collapse on warps 0–7, post / comb on warp 8
//            (P2400, P2404, P2405, P2406; rows in blocks of 128 a CTA beyond 128)
// prefill    post + pre: k_pf — 64 chunks × groups of 2 blocks of 16 rows, one launch: fn once a CTA, the next block's
//            inputs in flight under the partials (4 rows a lane chain), the last chunk CTA of a block finishes it from
//            L2 (ticket), 4 rows a collapse pass (P2402, P2403). pre / layer-0 pre: k_chunk over blocks of 16 rows
//            + k_rows (P2401; once a forward).
// head       one CTA a row (once a forward).
// patches (patches.def 651–652, 675; each bitwise the base above):
// P2407       prefill post + pre and layer-0 pre: k_pf2 — k_pf's work with a 9th warp taking the tickets (named
//            barriers; the block loop never waits on the fence / atomic) and 4 blocks a CTA (G53_MHC_PF_NB 2 / 4)
// P2408       with P2407: a finished full aligned block's partial lines discarded from L2 once read (no write-back)
// P2409       dec kind: k_chunk lets k_rows launch right after its griddepcontrol.wait (k_rows resident, its norm weights
//            loaded, waiting for the chunks) instead of at its end
//
// ---- day-1 checklist (docs/ladder.md) ------------------------------------------------------------------------------------
// Family: mHC (norm + hyper-connection mixer)  Format: fn bf16 (layer 0 broadcast fp32), R / out / inp bf16, fp32 math
// Regimes: decode ≤16 | mid 17–128 | prefill >128 (Kind::prefill at any M) | long ctx: n/a (no keys)
// - One entry per regime with a step-kind flag from the model (Kind::dec / Kind::prefill); M picks the kernel only
//   inside a kind (dec: k_chunk + k_rows at every M; prefill: k_pf / k_chunk-blocks at every M).
// - Floor: bytes = fn (786 KB; layer 0 393 KB) + per row R in 32 KB + out 8 KB + R' 32 KB + inp 8 KB; GB10 273 GB/s.
// - Bits: dec + mid = one chain / fold order at every M (rows alone == batched); prefill = its rounding point (bf16 R'),
//   the same chains (chunk invariant).
// - v1 hooks: PDL entry (fn TMA + norm / sb / line prefetches before griddepcontrol.wait; dependents launched early),
//   quad fn loads (packed at upload), workspace partials + PDL finish (fixed fold), epilogue = the fused RMSNorm in
//   the collapse; graph-capturable (no host sync; the tickets reset by the finishing CTA), main stream only.
// - Mid: fn from DRAM once per chunk for all rows (one CTA a chunk). Prefill: one launch, partials through L2.
// - Tests: engine/tests/test_mhc.py (common) — official torch op, every schedule == the base (one CTA a row; poisoned
//   workspace), row ranges.
#pragma once
#include <cstdint>
#include <string>

#include "core/common.h"
#include "kernels/mhc/mhc_policy.h"

namespace glm53f {
class Weights;
}

namespace glm53f::mhc {

// ---- shape (config.json; the kernels' layouts follow from these) ----------------------------------------------------
constexpr int kStreams = 4;                           // hc_mult
constexpr int kHidden = 4096;                         // hidden_size
constexpr int kHcDim = kStreams * kHidden;            // 16384
constexpr int kMix = kStreams * (kStreams + 2);       // 24 mixer rows: pre 4, post 4, comb 16
constexpr int kSinkhorn = 20;                         // hc_sinkhorn_iters
constexpr float kHcEps = 1e-6f;                       // hc_eps (pre, Sinkhorn)
constexpr float kRmsEps = 1e-5f;                      // rms_norm_eps (the mixer factor)
constexpr float kNormEps = 1e-5f;                     // input / post_attention / final norm variance_epsilon
constexpr float kPostMult = 2.0f;                     // mhc_post_mult_value
constexpr int kMaxRowsDefault = 16384;                // reserve() default (prefill chunks up to 16K rows)

enum class Kind : int { dec = 0, prefill = 1 };      // from the caller: decode / verify / draft vs prefill chunk

// the mHC library's policy (kernels/mhc/mhc_policy.h)
struct Policy {
  static constexpr bool kFnF32 = false;  // fn bf16 (exact)
  static constexpr mhclib::Factor kFactor = mhclib::Factor::rsqrt_eps;
  static constexpr float kFactorEps = kRmsEps, kHcEps = mhc::kHcEps, kNormEps = mhc::kNormEps, kPostMult = mhc::kPostMult;
  static constexpr int kSinkhorn = mhc::kSinkhorn;
  static constexpr mhclib::Col kCol = mhclib::Col::mul0;
  static constexpr bool kEmbedFromR = false;  // pre_embed reads e and writes R = [e, e, e, e]
};

struct MhcW {
  uint16_t* fnq = nullptr;  // device bf16 [kHidden][24][4]: fn[n][j·4096 + h] at q = 4h + j (quad h = its 4 streams)
  float* fnb = nullptr;     // device fp32 [kHidden / 4][24][4]: the broadcast fn (layer 0's attention mixer only)
  float* sb = nullptr;      // device [27]: base[24], scale[3]
  bf16* nw = nullptr;       // device [4096]: the fused RMSNorm weight (bf16)
};

// fn: [24][16384] bf16 bits as stored; base fp32 [24]; scale fp32 [3]; norm [4096] bf16 bits (norm_f32: fp32 values,
// rounded RN); broadcast: also build fnb (layer 0's attention mixer).
MhcW upload_host(const uint16_t* fn, const float* base, const float* scale, const void* norm, bool norm_f32,
                 bool broadcast);
// From the checkpoint: <prefix>hc_attn_* + input_layernorm (ffn = false) or hc_ffn_* + post_attention_layernorm;
// prefix e.g. "model.language_model.layers.7.". broadcast for layer 0's attention mixer.
MhcW upload(const Weights& W, const std::string& prefix, bool ffn, bool broadcast);
void release(MhcW& m);

// The chunk-partial workspace (fp32, 6.5 KB a row: [row / 16][64 chunks][16 rows][25] in 128-B-aligned regions)
// and the tickets (one a row): once at load, before any graph capture, for the largest absolute row of any call.
// Calls on overlapping rows must not run concurrently (they would anyway conflict on R); the plain entries above use
// rows 0 … M − 1 of it (main stream only), the _rows entries their absolute rows.
void reserve(int max_rows = kMaxRowsDefault);

// Layer 0's attention pre: e [M, 4096] (the embedding) → R = [e, e, e, e] written, post, comb, inp. m: fnb set.
void pre_embed(const MhcW& m, const bf16* e, bf16* R, int M, float* post, float* comb, bf16* inp, Kind k,
               cudaStream_t s);
// One sublayer's post and the next sublayer's pre (every boundary but the first and the last): R ← R' in place;
// post / comb read (this post), then overwritten (the next pre); inp = the next sublayer's normalized input.
void post_pre(const MhcW& m, const bf16* out, bf16* R, int M, float* post, float* comb, bf16* inp, Kind k,
              cudaStream_t s);
// A pre on a stored residual (official MHCPreOp on a bf16 R; not used by the step: GLM's only standalone pre is layer 0).
void pre(const MhcW& m, const bf16* R, int M, float* post, float* comb, bf16* inp, Kind k, cudaStream_t s);
// The last layer's post + hc_contract (+ model.norm when norm_w): h [M, 4096]; Rout (nullable) gets R'.
void head(const bf16* out, const bf16* R, const float* post, const float* comb, int M, bf16* Rout, const bf16* norm_w,
          bf16* h, cudaStream_t s);

// ---- row ranges (sequence-parallel boundary, lanes) ------------------------------------------------------------------
// The same ops on rows [r0, r0 + n) of a step's buffers: every pointer at the step's row 0, only those rows read and
// written. Each row's bits are those of a whole-step call (every kernel is row-wise: a row never depends on the call's
// other rows, its row range or its block position) — SP halves, lanes and whole calls agree bitwise per row.
// The workspace rows and tickets are the absolute rows r0 … r0 + n − 1 (reserve(max_rows) ≥ r0 + n), so calls on
// disjoint ranges may also run concurrently on different streams (e.g. a rank's own half and the peer's).
// How `model` calls it (SP boundary, rank r, lane k; Lanes::own / half):
//   mhc::Step st{b.O, b.R, b.PO, b.CO, b.X};
//   mhc::post_pre_rows(W.mix_ffn, st, Ln.own(k, r), Ln.half(k), mhc::Kind::prefill, s);   // or PCtx's (c.r0, c.n)
// then all-gather X's rows (the next sublayer's input); R / post / comb stay on the own rows — the next boundary on
// the same rows reads them there (and O's own rows: a reduce-scatter's half). pre_embed_rows: st.out = e.
struct Step {
  const bf16* out;  // [M][4096] the sublayer output (pre_embed: e)
  bf16* R;          // [M][4][4096] residual streams, R ← R' in place (pre_embed: R = [e, e, e, e] written)
  float* post;      // [M][4]
  float* comb;      // [M][16]
  bf16* inp;        // [M][4096] the next sublayer's normalized input
};
void post_pre_rows(const MhcW& m, const Step& st, int r0, int n, Kind k, cudaStream_t s);
void pre_embed_rows(const MhcW& m, const Step& st, int r0, int n, Kind k, cudaStream_t s);
// head on rows [r0, r0 + n): reads st.out / st.R / st.post / st.comb, writes h (and Rout when non-null) on those rows
void head_rows(const Step& st, int r0, int n, bf16* Rout, const bf16* norm_w, bf16* h, cudaStream_t s);

// tests
void force_base(bool on);      // every call through the base (one CTA a row) — the reference schedule
float* workspace();            // the partial workspace (poisoning)
size_t workspace_bytes();
void pf_blocks(int nb);  // P2407's row blocks a CTA (2 or 4; default G53_MHC_PF_NB or 4)

}  // namespace glm53f::mhc

namespace glm53f {
using MhcPolicy = mhc::Policy;
}
