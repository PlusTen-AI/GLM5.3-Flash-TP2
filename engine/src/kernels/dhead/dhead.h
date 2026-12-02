// dhead.h — the MTP drafter's glue kernels (model/mtp.cc): the embedding lookup with upstream's position-0 zeroing,
// the fused eh input (two RMSNorms side by side), RMSNorm and fused add + RMSNorm at the reference's rounding points
// (tools/ref/glm53f_ref.py rmsnorm / add_rmsnorm: fp32 statistics, (x · rsqrt(mean(x²) + eps)) · w in fp32, one bf16
// rounding; the add rounded to bf16 before its norm). One CTA a row, a fixed reduction tree: deterministic, a row's
// result never depends on M or on the other rows.
// Family: drafter glue  Format: bf16  Regimes: decode / mid (draft rows) · prefill (feed rows) — one kernel, row-wise.
#pragma once
#include "core/common.h"

namespace glm53f::dhead {

constexpr int kH = 4096;         // hidden_size
constexpr float kEps = 1e-5f;    // rms_norm_eps (enorm, hnorm, input / post_attention_layernorm, shared_head.norm,
                                 // q_a / kv_a layernorm)

// e[m] = table[ids[m] − off] when off ≤ ids[m] < off + rows and (pos null or pos[m] ≠ 0), else 0 (this rank's
// vocab-parallel half; the caller all-reduces). ids, pos: device [M].
void embed(const bf16* table, int off, int rows, const int* ids, const int* pos, int M, bf16* e, cudaStream_t s);
// x8[m] = [RMSNorm(e[m]; we) ‖ RMSNorm(h_m; wh)] [M][8192], h_m = hp ? hp[m] : h + m·ldh (hp: device [M] row pointers)
void eh_in(const bf16* e, const bf16* const* hp, const bf16* h, long ldh, const bf16* we, const bf16* wh, int M,
           bf16* x8, cudaStream_t s);
// y[i] = RMSNorm(x[r_i]; w) over n columns (n % 8 == 0, n ≤ 4096), r_i = rows ? rows[i] : i; strides in elements
void rmsnorm(const bf16* x, long ldx, const int* rows, const bf16* w, int n, int M, bf16* y, long ldy, cudaStream_t s);
// rmsnorm, and in the same launch cy[i] = c[r_i] (bf16 rows of 4096, contiguous — the drafter's XN rows; P3000: a row
// gather folded into the norm)
void rmsnorm_cp(const bf16* x, long ldx, const int* rows, const bf16* w, int n, int M, bf16* y, long ldy, const bf16* c,
                bf16* cy, cudaStream_t s);
// r = bf16(a[m] + res[i_m]) (i_m = rows ? rows[m] : m), y[m] = RMSNorm(r; w) over 4096; r stored when rr != null
void add_rmsnorm(const bf16* a, const bf16* res, const int* rows, const bf16* w, int M, bf16* rr, bf16* y,
                 cudaStream_t s);

// kv_b straight from the checkpoint's MXFP8 (e4m3 [16384][512] this rank's heads, ue8m0 [16384][16] per 32 latent
// columns) — the drafter's "kv_b FP8 direct" variant of kernels/mla's bf16 absorb / v-up (half the bytes). Products of
// exact operands (e4m3 · 2^(s−127) is exact in fp32) in fp32, fixed order, one bf16 rounding; row-wise (any M):
//   absorb8  q_lat[m][h][n] = bf16(Σ_{k<256} q[m][256h + k] · W[512h + k][n])        (32 heads, n < 512)
//            order: per lane its 8 rows k ≡ (4w + r) mod 32 in ascending k (fma chain from 0), the 4 r of a warp by
//            xor 8, 16, then the 8 warps in order
//   vup8     o[m][256h + v] = bf16(Σ_{n<512} o_lat[m][h][n] · W[512h + 256 + v][n])
//            order: per lane its 16 n ascending (fma chain), then xor 16, 8, 4, 2, 1
void absorb8(const bf16* q, long ldq, const uint8_t* w, const uint8_t* sc, int M, bf16* q_lat, cudaStream_t s);
void vup8(const bf16* o_lat, const uint8_t* w, const uint8_t* sc, int M, bf16* o, long ldo, cudaStream_t s);

// P3001 mtp_qs_side: the draft logits rows of chain step k into core/spec's q rows — row b (lf + b·V) to
// qs + (slot[b]·ldslot + k)·V when temp[b] > 0 (a sampled draft: the accept test reads the row it was drawn from); slot,
// temp: device [B]. A plain copy (float4), any stream.
void qs_rows(const float* lf, int B, int V, const int* slot, const float* temp, float* qs, long ldslot, int k,
             cudaStream_t s);

// tests: one warp that holds stream s for ns nanoseconds (globaltimer) and touches no memory — a one-GPU stand-in's
// collective latency (tests/bind/mtp_test.cpp)
void t_spin(long long ns, cudaStream_t s);

}  // namespace glm53f::dhead
