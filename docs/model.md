# GLM-5.3-Flash — what one forward pass computes

The model's behaviour (formulas, selection and routing rules, what is computed) follows zai's code in upstream vLLM
main @ `1b9e16f` (`ref/upstream-vllm/repo`: `vllm/models/glm5next/{common,nvidia}`, `vllm/model_executor/layers/mhc.py`,
`vllm/model_executor/kernels/mhc/`). How the checkpoint's formats are applied (csf scale decode, NVFP4 W4A16, MXFP8
W8A16, FP8-block activation quantization) follows the NVIDIA card's stack, `local-inference-lab/vllm` `dev/karmic-kraken`
@ `8244d1c4` with b12x (`local-inference-lab/flashinfer` @ `9873d7a3`). Checkpoint `nvidia/GLM-5.3-Flash-FP4-Local` @
`76348ddb`. Text, images and video: the vision tower follows upstream's module
(`tools/ref/glm53f_vision_ref.py`).

Implementation is free (accumulation order, fusion, where a bf16 rounding sits, M-dependent switches) as long as it is
lossless (never below the precision listed here), deterministic and batch-invariant; where upstream leaves a choice
open (tie order) any fixed rule. Upstream's own bf16 materialisations are listed as information, not as bits to mirror.
The reference `tools/ref/glm53f_ref.py` is the plain math below in upstream's precision.

Citations: `U:` = `vllm/` of upstream @ `1b9e16f`, `UC:` = its `csrc/` (files outside the sparse checkout read with
`git show 1b9e16f:<path>`); `F:` = `vllm/` of the fork @ `8244d1c4`, `FC:` = its `csrc/`; `B:` =
`flashinfer/experimental/b12x/` @ `9873d7a3`; `GN:` = `U:models/glm5next/`. Tensor names are under
`model.language_model.` unless said otherwise.

## Shapes (`config.json` `text_config`; constants upstream fixes in code)

| | |
|---|---|
| hidden H | 4096; residual carried as 4 streams (mHC `hc_mult` 4, Sinkhorn 20, `hc_eps` 1e-6, post multiplier 2.0 `GN:common/model.py:138`) |
| layers | 45 = KDA at all but 3,7,…,43 (34) + DSA at 3,7,11,…,43 (11); dense MLP 0–2, MoE 3–44 |
| KDA | 64 heads × 128 (q, k, v), short conv 4, `linear_lower_bound` −5, low-rank gates f (128) and g (128) |
| DSA | MLA 64 heads, q_lora 1536, kv_lora 512, qk 256 NoPE (rope 0), v 256; indexer 32 heads × 128, kpool 4, top 2048 tokens |
| MoE | 288 routed top-8 (sigmoid + bias `noaux_tc`, renorm, ×2.5), expert inter 2048, 1 shared (inter 2048), `swiglu_limit` 10 |
| dense MLP | inter 12288, `swiglu_limit` 10 |
| vocab | 154,880 · eos 154820/154827/154829 · pad 154820; logit scale 1.0 (`GN:common/model.py:142`); untied |
| MTP | 1 layer (index 45): DSA + MoE, no mHC; `index_share_for_mtp_iteration` true |
| eps | RMSNorm 1e-5 (`rms_norm_eps`), mHC mixer 1e-5, indexer k LayerNorm 1e-6, KDA o_norm 1e-5, q/k l2norm 1e-6 |

## Number formats (as the checkpoint labels them, native MMA)

Every linear is `y = x Wᵀ` with exact products and an fp32 sum; its output is a bf16 tensor. Activations are
quantized as the format defines (next section); weight dequantization is exact.

| format | where (`quantization_config`) | dequant (exact) | activation |
|---|---|---|---|
| MXFP8 `[1,32]` | KDA q/k/v/o, dense MLP gate/up/down, `lm_head` | `e4m3 · 2^(e8m0−127)` per 32 along K, exact in bf16 (`U:model_executor/layers/quantization/utils/mxfp8_utils.py:280-293`) | MXFP8 dynamic (W8A8) |
| MXFP8 group 32 | MTP: q_a, kv_a, q_b, o, indexer wq_b, shared expert (kv_b → bf16 W_UK/W_UV, wk → bf16 fused GEMM, weights_proj → fp32, as upstream) | same | MXFP8 dynamic (W8A8) |
| FP8_PB_WO `[128,128]` | DSA q_a, kv_a, q_b, o; shared experts 3–44 | `e4m3 · s[n/128, k/128]` (fp32, stored `[ob,1,ib,1]`, `F:model_executor/layers/quantization/modelopt.py:2244-2299`) | dynamic FP8, below (W8A8) |
| NVFP4 + csf | routed experts 3–44 | `e2m1 · e4m3[n, k/16]` exact in bf16; `weight_scale_2` (fp32) multiplies the fp32 sum (equal for gate and up, `F:…/quantization/utils/nvfp4_csf_utils.py:164-165`) | NVFP4 dynamic with the checkpoint `input_scale` (W4A4) |
| W4A16_NVFP4 | MTP routed experts | same, plain e4m3 scale tensor | bf16 (W4A16, as labelled) |
| bf16 | `tensors/native-QB`: KDA b/f_a/f_b/g_a/g_b, DSA kv_b, indexer wq_b/wk/weights_proj; router, embedding, `eh_proj`, norms, mHC fn | — | bf16 |

- csf_32x2_v1 scales (`F:model_executor/layers/quantization/nvfp4_csf.py:154-253`, decoder
  fork `tests/quantization/csf_fixtures.py:133-170`): logical bytes `[rows, K/16]` (gate/up 2048×256, down 4096×128) =
  per-row `bases` + 4-bit `codes` + sparse `exceptions`. Stream: per 128-row tile, per 4-column group (`page =
  group // 32`), columns c, c+2, row offsets 0/32/64/96: a 32×2 block of 32 bytes, byte i = row r+i, low nibble col c,
  high nibble c+1, value `bases[row] + nibble`; block b's exceptions are `exceptions[page_bases[page]/2 +
  offsets[b+page] : … + offsets[b+page+1]]`, record `(value << 8) | (2·row + col)`. Lossless; vectorised in
  `tools/ref/glm53f_load.py:csf_decode` (cross-checked equal to the direct port on layer 3 expert 0).
- Upstream itself runs FP8 / Quark MLA projections in bf16 (`GN:common/model.py:1660-1669`); this checkpoint is
  ModelOpt mixed, whose formats the table above applies. ModelOpt algo → (weight, activation) keys:
  `MXFP8` → (`kMxfp8Static`, `kMxfp8Dynamic`), `NVFP4` → (`kNvfp4Static`, `kNvfp4Dynamic`), `W4A16_NVFP4` →
  (`kNvfp4Static`, none), `FP8_PB_WO` → (`kFp8Static128BlockSym`, `kFp8Dynamic128Sym`)
  (`U:model_executor/layers/quantization/modelopt.py:3450-3471`; the MoE method switches on `W4A16_NVFP4`, `:924-943`).

## Activation quantization

Upstream files: `U:model_executor/layers/quantization/utils/mxfp8_utils.py` (MX), `UC:quantization/fp4/nvfp4_utils.cuh`
and `U:model_executor/layers/quantization/utils/nvfp4_emulation_utils.py` (NVFP4 kernel and its torch reference),
`U:model_executor/layers/fused_moe/oracle/nvfp4.py` + `U:…/quantization/utils/flashinfer_fp4_moe.py` (which scale the
MoE uses). e4m3 / e2m1 conversions round to nearest even with saturation.

**MXFP8 (W8A8)** — every `MXFP8` linear, per token, per 32-wide K block. The formula is upstream's torch path
`_mxfp8_e4m3_quantize_torch` (`mxfp8_utils.py:40-88`, lines 61-72), which the engine and the reference use. On GB10
upstream dispatches to FlashInfer's `mxfp8_quantize` instead (capability ≥ 100, `:224-266`; its source is not in our
refs), which may pick the scale differently exactly at power-of-two amax edges:

```
amax = max(max|x_blk|, FLT_MIN)
e    = clamp(ceil(log2(amax / 448)) + 127, 0, 254)          # UE8M0 byte
q    = e4m3_rn(x / 2^(e−127))                                # |x/2^(e−127)| ≤ 448 by construction
y    = Σ_blk (Σ_{k∈blk} q·q_w) · 2^(e−127) · 2^(e_w−127)      # fp32; both operands exact in bf16 after scaling
```

**FP8_PB_WO (W8A8)** (`F:model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:69-74`,
`FC:libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu:44-90`): per token, per 128-wide K group
`s = max(amax, 1e-10)/448` (fp32, not a power of two), `q = e4m3_rn(clamp(x/s, ±448))`;
`y = Σ_g (Σ_{k∈g} q·W8) · s_x[g] · s_w[n/128, g]` in fp32. `q_a ‖ kv_a` share one activation quantization.

**NVFP4 (W4A4)** — routed experts of layers 3–44, per token, per 16-wide K block, with a global scale `G`
(`nvfp4_utils.cuh:221-300`, lines 263-268 and 283-297; torch reference `nvfp4_emulation_utils.py:777-806`):

```
s  = e4m3_rn(min(G · amax_blk / 6, 448))                     # block scale (UE4M3, s ≥ 0)
q  = e2m1_rn(clamp(x · G / s, ±6))      (q = 0 when s = 0)    # values {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even
x ≈ q · s / G
y  = (Σ_blk (Σ_{k∈blk} q·q_w) · s · s_w) · (weight_scale_2 / G)   # fp32; q·s and q_w·s_w exact in bf16
```

(the CUDA kernel forms `1/6` and `G/s` with `rcp.approx.ftz`; the math above is the exact form.)

Which `G` (the checkpoint stores `input_scale` per expert and projection, `x_amax/(448·6)` calibrated; gate and up are
equal per expert, values differ across experts — layer 3: 0.00088–0.00124, down 0.0076–0.0372):
- upstream on sm12x auto-selects FlashInfer CUTLASS (TRT-LLM and CuteDSL are SM100-only; selection order
  `oracle/nvfp4.py:234-270`, `experts/flashinfer_cutlass_moe.py:135-187`), a backend with input scales shared by all
  experts (`oracle/nvfp4.py:72-86`): **gate/up input**: `G₁ = 1 / max_{e, proj∈{gate,up}} input_scale` — one value per
  layer (`flashinfer_fp4_moe.py:495-503`, `quant_utils.py:81-100`, `oracle/nvfp4.py:583`); the token is quantized once
  for all its experts. **down input**: `G₂ = 1 / max_e down_proj.input_scale` — also one value per layer, applied to the
  bf16 activation `a` of every expert.
- per-expert variant (vLLM CUTLASS, the fork's b12x A4): `G₁,e = 1 / max(gate, up input_scale_e)`,
  `G₂,e = 1 / down input_scale_e` (`flashinfer_fp4_moe.py:505-506`; `F:…/nvfp4_csf_utils.py:167, 176-177`).
- The engine and the reference use the upstream sm12x form (one `G₁`, one `G₂` per layer). `weight_scale_2` of gate
  and up is one value per expert (`modelopt.py:1139-1147`).

W4A16 (MTP experts, `W4A16_NVFP4`) keeps bf16 activations: `y = (x · W_deqᵀ) · weight_scale_2`.

## Embedding

`e = embed_tokens[x]` bf16. TP: vocab-parallel lookup + all-reduce (exact: one non-zero).

## mHC (every sublayer, layers 0–44)

Per layer two mixers, attention (`hc_attn_fn` [24, 16384] stored bf16, used as fp32; `hc_attn_base` [24];
`hc_attn_scale` [3], fp32) and FFN (`hc_ffn_*`). Residual streams `R` [T, 4, H]. Math (`U:model_executor/kernels/mhc/torch.py:48-147`,
order `GN:common/model.py:691-798`):

```
pre-mixer(R, fn, base, scale, w):
  x     = R.flatten (16384)                                     fp32
  mixes = (x @ fnᵀ) · rsqrt(mean(x²) + 1e-5)                     fp32      (torch.py:104-106)
  pre   = sigmoid(mixes[0:4]·scale0 + base[0:4]) + 1e-6
  post  = 2 · sigmoid(mixes[4:8]·scale1 + base[4:8])
  comb  = softmax_j(mixes[8:24].view(4,4)[i][j]·scale2 + base[8:24]) + 1e-6
  comb /= Σ_i comb + 1e-6;  19× { comb /= Σ_j comb + 1e-6;  comb /= Σ_i comb + 1e-6 }         (torch.py:109-123)
  y     = Σ_i pre_i · R_i                                        fp32
  input = RMSNorm(y; w) → bf16  (sublayer input)
post(out, R, post, comb):  R'_j = post_j · out + Σ_i comb[i][j] · R_i   (fp32 sum; R' carried as bf16, torch.py:135-147)

layer 0: R = [e, e, e, e] (hc_expand, U:model_executor/layers/mhc.py:1039-1041), then pre-mixer
each layer L: (post_a, comb_a, a_in) = pre-mixer(R, hc_attn_*, input_layernorm);  a_out = Attn_L(a_in)  [all-reduce #1]
              R = post(a_out, …);  (post_f, comb_f, f_in) = pre-mixer(R, hc_ffn_*, post_attention_layernorm)
              f_out = FFN_L(f_in)  [all-reduce #2];  R = post(f_out, …)  (fused into layer L+1's pre)
after 44: h = mean_i R_i → bf16 (hc_contract, mhc.py:1044-1046)
```

Precision needed: fp32 for the mixer (projection, RMS, sigmoid/softmax/Sinkhorn), the post sum and `y`; bf16 for the
carried streams, the sublayer input and `h`. Upstream rounding points (CUDA = TileLang, `U:model_executor/kernels/mhc/`):
the sublayer input is `bf16(bf16(y) · rsqrt(mean(y²)+1e-5) · w)` — statistics from the fp32 `y`, values from `bf16(y)`
(`tilelang_kernels.py:456-526`, line 501); at ≤ 32 tokens the fused post+pre kernel feeds the **unrounded fp32**
R' to the mixer (`mhc_fused_tilelang`, `tilelang_kernels.py:693-812`, lines 767-780; `_FUSED_POST_PRE_MAX_TOKENS = 32`,
`:64`, `:79-115`), above 32 a separate post kernel stores bf16 R' and the mixer reads that (`tilelang.py:881-930`).
The engine's choice (mhc family): decode/verify steps mix from the unrounded post sum, prefill chunks from bf16 R';
the reference does the same by step kind (its prefill is 64 rows, decode 1 row: identical to upstream's switch).
`norm_weight` is a bf16 parameter; the checkpoint stores `post_attention_layernorm.weight` (0–44) and `model.norm.weight`
as F32, which the bf16 parameter rounds (final norm |Δ| ≤ 3.9e-3).

**(b) GLM's mHC vs ERNIE's.** Same skeleton (pre/post/comb 4/4/16, sigmoid + 1e-6, 2·sigmoid, softmax + 1e-6,
column-first Sinkhorn 20 with eps 1e-6, `post_j·out + Σ_i comb[i][j]·R_i`, 4-copy layer-0 input, ERNIE's decode-time
use of the unrounded post sum = upstream's ≤ 32-token path). Different: (1) RMS factor `rsqrt(mean(x²) + 1e-5)` here vs
ERNIE `1/(sqrt(Σx²/16384) + 1e-6)`; (2) the sublayer-input norm takes statistics from fp32 `y` (ERNIE norms
`bf16(y)`); (3) the head is a plain mean of the 4 streams, ERNIE has a learned `mhc_contract` mixer; (4) `fn` is stored
bf16; (5) no separate post-all-reduce norm. The ERNIE mHC kernel ports as a skeleton with these policy points changed.

## KDA layer (34 layers)

Tensors (`self_attn.`): `q/k/v_proj` [8192, 4096] MXFP8, `b_proj` [64, 4096], `f_a_proj` [128, 4096], `f_b_proj` [8192, 128],
`g_a_proj` [128, 4096], `g_b_proj` [8192, 128] (bf16), `q/k/v_conv1d` [8192, 1, 4] (bf16 stored, fp32 parameter
`GN:common/kda.py:257-284`), `A_log` [64] fp32, `dt_bias` [8192] fp32, `o_norm` [128], `o_proj` [4096, 8192] MXFP8.
Math (`GN:common/kda.py:804-853`; recurrence `GN:nvidia/ops/third_party/kda/fused_recurrent.py:154-194`):

```
q,k,v | β_raw | f | z = x·[Wq;Wk;Wv;Wb;Wf_a;Wg_a]ᵀ           bf16 (one merged GEMM upstream, kda.py:474-489)
g_raw = f·Wf_bᵀ ,  g2 = z·Wg_bᵀ                               bf16 [64·128]
conv  : per channel c of q, k, v (history = last 3 inputs, zeros at sequence start)
        u_t[c] = silu( Σ_{j=0..3} w[c, j] · x_{t−3+j}[c] )      fp32 → bf16
per head h, per token, fp32 state S [V=128, K=128]:
  q̂ = q / sqrt(Σq² + 1e-6) · 128^−½      k̂ = k / sqrt(Σk² + 1e-6)          (fused_recurrent.py:159-162)
  g = −5 · sigmoid( exp(A_log_h) · (g_raw + dt_bias_h) )                     (c) the gate (kernels.py:1199-1203)
  β = sigmoid(β_raw_h)
  S ← S · diag(exp(g));  v' = β (v − S k̂);  S ← S + v' k̂ᵀ;  o = S q̂ → bf16    (fused_recurrent.py:176-194)
y     = RMSNorm_h(o) · w_onorm · sigmoid(g2)   (per head over 128, eps 1e-5) → bf16   (FusedRMSNormGated, kda.py:524-528)
a_out = y·Woᵀ                                    row-parallel → all-reduce #1
```

**(c) The exact KDA gate**: `g[h,k] = −5 · σ(exp(A_log[h]) · (f_b(f_a(x))[h,k] + dt_bias[h,k]))` (upstream writes it
`lb / (1 + exp(−exp(A)·(g + bias)))`, `kernels.py:1201-1203`; `kda_safe_gate`, `kda.py:550-553`), fp32 from the bf16
`f_b` output; the state decays by `exp(g) ∈ (e⁻⁵, 1)` per key channel before the delta-rule update. Not the
softplus form, which applies only without the bound.

Precision: S fp32, the per-token math fp32; bf16 materialisations upstream has: q/k/v/β_raw/g_raw/g2 (GEMM outputs),
conv output, `o` before the gated norm (unfused path), `y`. Prefill upstream runs a chunked form (`chunk_kda` /
FlashKDA, same recurrence); the reference runs the token recurrence for every row. Cache per sequence: S fp32
[64, 128, 128] + conv history 3 × 3·8192.

## DSA layer (11 layers)

Tensors: `q_a_proj` [1536, 4096], `kv_a_proj_with_mqa` [512, 4096] (no rope rows), `q_b_proj` [16384, 1536], `o_proj`
[4096, 16384] FP8_PB_WO; `kv_b_proj` [32768, 512] bf16; `q_a_layernorm` [1536], `kv_a_layernorm` [512]. Math
(`U:model_executor/layers/mla.py:165-260`, `GN:common/attention.py:417-624`, absorbed MQA
`U:model_executor/layers/attention/mla_attention.py:1517-1549, 1618, 1336`):

```
q_a, c_raw = split(x·[Wq_a; Wkv_a]ᵀ)        bf16 1536 | 512
q_c = RMSNorm(q_a);  c = RMSNorm(c_raw)        bf16; c = the latent KV cache row (cached as fp8_ds_mla)
q   = q_c·Wq_bᵀ                               bf16 [64, 256]
tokens = Indexer(x, q_c, t)                    (below)
per head h:  W_UK_h = kv_b[512h : 512h+256], W_UV_h = kv_b[512h+256 : 512h+512]     ([256, 512] each)
  q̃ = q_h · W_UK_h  (bf16 out)   s_t = q̃ · c_t / 16 (scale 256^−½, attention.py:453)   p = softmax(s) fp32
  o_h = Σ_t p_t c_t (bf16)        v_h = o_h · W_UV_hᵀ (bf16)
a_out = concat_h(v_h)·Woᵀ                       row-parallel → all-reduce #1
```

RMSNorm: `x · rsqrt(mean(x²) + eps) · w`, fp32, one bf16 output rounding (`UC:layernorm_kernels.cu:73, 94`). Upstream
fuses the two norms (`fuse_qkv_rmsnorm=True`, `attention.py:616`; `mla.py:211`).

### Indexer

Tensors (`self_attn.indexer.`): `wq_b` [4096, 1536], `wk` [128, 4096], `weights_proj` [32, 4096] (bf16; MXFP8 in 45),
`k_norm` weight/bias [128], `index_kpool_compress_gate` [128, 4096], `index_kpool_compress_ape` [4, 128].
Math (`GN:common/attention.py:340-414`, kernels `GN:nvidia/ops/kpool_compress.py`, op `GN:nvidia/sparse_indexer.py:121-505`):

```
qi   = q_c·Wq_bᵀ  [32, 128] bf16
k    = LayerNorm_fp32(x·Wkᵀ; k_norm, eps 1e-6) → bf16                       (attention.py:68-73, 285)
wts  = fp32(x) · fp32(Wp)ᵀ  [32] fp32 (head gate kept fp32 against near-tie pool flips, attention.py:205-224)
gate = x·Wgateᵀ  [128] bf16                                                     (attention.py:393)
query: z = bf16( H128 · fp32(qi_h) / sqrt(128) )   (Walsh–Hadamard butterflies, strides 1…64, kpool_compress.py:28-47)
       sq = 2^ceil(log2(max(amax|z|, 1e-4) · (1/448)));  q8 = e4m3(clamp(z / sq, ±448))       (:63-107)
       w_h = wts_h · sq_h · 128^−½ · 32^−½                                                     (attention.py:386, :77-82)
pool p (tokens 4p..4p+3, formed when 4p+3 is seen; :140-266, decode :470-645):
       per dim d: e_j = gate_{4p+j}[d] + ape[j][d];  K_p[d] = Σ_j softmax_j(e)[j] · k_{4p+j}[d]   fp32
       z = bf16( H128 · bf16(K_p) / sqrt(128) );  sk = 2^ceil(log2(max(amax|z|,1e-4)·(1/448)));  k8 = e4m3(z/sk)
score, query at t, complete pools p < ⌊(t+1)/4⌋:  logit_p = Σ_h w_h · relu(q8_h · k8_p · sk_p)   fp32
       (DeepGEMM fp8_mqa_logits, sparse_indexer.py:455-466; = sk_p · Σ_h w_h relu(q8_h·k8_p) since sk > 0)
select: top-512 pools (select_k = index_topk // index_kpool, sparse_indexer.py:417); fewer complete pools → all
tokens: {4p+o : p selected, o=0..3} ∪ {4⌊(t+1)/4⌋, …, t}                 (expand_pools_and_append_tail, kpool_compress.py:862-905)
```

**(a) `index_topk` 2048 is in tokens**: 2048 / kpool 4 = 512 pools are selected (`sparse_indexer.py:414-417`) and
expanded back to 2048 tokens; the incomplete tail pool (0–3 tokens up to t) is always appended (the config requires
`index_kpool_always_select_tail`, `GN:common/model.py:174-183`), so a query attends at most 2051 tokens. With ≤ 2048
tokens of context every token ≤ t is selected (exact causal fill, `GN:common/sparse_indexer.py:128-149`). Tie order
among equal pool logits is left open upstream (backend top-k); the reference takes lower pool index first.

Precision: `wts` and the logits fp32; q8/k8 are e4m3 with power-of-two scales by definition of the cache; bf16 points
upstream has: qi, k, gate, the pooled K before and after the Hadamard, the rotated query.

## MoE (layers 3–44 and MTP)

Tensors (`mlp.`): `gate.weight` [288, 4096] bf16, `gate.e_score_correction_bias` [288] fp32; experts NVFP4 (gate/up
[2048, 4096], down [4096, 2048]); `shared_experts.*` FP8_PB_WO (MXFP8 in 45). Math (`GN:common/model.py:239-465`,
router `U:model_executor/layers/fused_moe/router/gate_linear.py:302-383`, top-k `UC:moe/topk_softmax_kernels.cu`):

```
logit = fp32(x · W_gateᵀ)                         bf16 × bf16, fp32 out, replicated on every rank
s     = sigmoid(logit);  choice = s + bias;  ids = top-8 of choice (ties: lower id in the CUDA kernel, :651)
w_k   = s_{id_k} · 2.5 / Σ_k s_{id_k}               renorm, then routed_scaling_factor in the router (ROUTER mode, model.py:246)
xq    = NVFP4(x; G₁)  once per token (layers 3–44; MTP: x stays bf16)
expert e:  g = (xq·W_gateᵀ)·gs_e/G₁,  u = (xq·W_upᵀ)·gs_e/G₁   fp32
           a = silu(min(g, 10)) · clamp(u, −10, 10) → bf16                 (gate clamped above only, up both sides)
           y_e = (NVFP4(a; G₂)·W_downᵀ) · gs₂,e/G₂ → bf16
routed = Σ_k w_k · y_{id_k}  (fp32) → bf16;   f_out = shared + routed → bf16  → all-reduce #2
```

Precision: router logits and weights fp32, expert accumulators fp32; bf16 points: `a`, `y_e`, the routed sum, the
shared output. NVFP4 quantization of x and a: "Activation quantization" above (the same route structure as b12x's
oracle, `B:moe/_shared/kernels/reference.py:349-456`); combine `bf16(Σ_k w_k·bf16(y_k))` in fp32
(`B:moe/_shared/kernels/w4a16/kernel.py:283-289`). TP2: every rank holds inter 1024 of all 288 experts; per rank
`bf16(shared_r + bf16(Σ_k w_k·y_k,r))`, then the bf16 all-reduce.

## Dense MLP (0–2) and shared expert

`a = bf16(silu(min(g, 10))) · clamp(u, −10, 10) → bf16` (upstream CUDA rounds silu to bf16 first,
`UC:activation_kernels.cu:36-44`), `out = a·W_downᵀ` (row-parallel; dense → all-reduce #2, shared → summed with routed).

## Final norm and head

`h = mean_i R_i` → `model.norm` (RMSNorm, bf16 weight) → `lm_head` MXFP8 W8A8 → logits (bf16 linear output, upstream
upcasts for sampling; the engine keeps the fp32 sums, of which those are a rounding). Greedy: first index of the max. TP: vocab-parallel (77,440 per rank) + gather.

## MTP (layer 45) and the 5-draft chain

Tensors: `enorm`, `hnorm`, `eh_proj` [4096, 8192] bf16 (`nn.Linear`, replicated), `input_layernorm`,
`post_attention_layernorm`, `shared_head.norm`, a DSA layer (own latent cache and indexer) and an MoE. No
`shared_head.head`: draft logits use the target `lm_head`; `embed_tokens` shared. Math (`GN:common/mtp.py:88-114`,
`GN:nvidia/ops/fused_eh_norm.py:17-49`, non-mHC decoder path `GN:common/model.py:705-721`):

```
pair at draft position i: token x_{i+1}, target hidden h_i (the model's post-norm output)
e   = embed(x_{i+1}),  e = 0 at position 0                                    (fused_eh_norm.py:39-41)
u   = [RMSNorm(e; enorm) ‖ RMSNorm(h_i; hnorm)] · W_ehᵀ   → bf16
a   = DSA_45(RMSNorm(u; input_layernorm))
r   = a + u → bf16;   m = MoE_45(RMSNorm(r; post_attention_layernorm))      (fused add + norm)
g_i = RMSNorm(m + r → bf16; shared_head.norm)                                 → recycled hidden and logits input
d   = argmax(lm_head(g_i))
```

Chain: step 0 runs over the new target rows (prefill: every prompt row i with x_{i+1}; decode: the accepted rows) at
the target positions and computes the MTP indexer selection; draft k ≥ 1 feeds `(d_k, g_prev)` at position p₀+k and
**reuses step 0's token list** of the last row (`set_skip_topk`, `compact_topk_indices`, `GN:common/mtp.py:175-186`):
drafts 2..5 attend only tokens ≤ p₀; their latent rows are still written; the indexer tail is snapshotted and
restored around the chain. 5 drafts = step 0 + 4 chained steps; the target verifies.

## TP2 placement (recommended per tensor group)

All-reduces per layer: #1 after the attention output projection, #2 after the MLP/MoE (shared + routed summed first),
bf16; a two-rank sum is order-free. mHC, norms and the router run replicated on identical reduced activations.

| group | split | note |
|---|---|---|
| `embed_tokens` | vocab rows ÷2 + all-reduce (exact) | or replicated (1.27 GB) to drop the collective |
| mHC fn/base/scale, all norms, router + bias | replicate | identical inputs on both ranks |
| KDA q/k/v, b, f_b, g_b, conv, A_log, dt_bias | by head (32/rank) | f_a, g_a, o_norm replicated (upstream shards 4/5 replicated, `kda.py:471-489`) |
| KDA o_proj | input columns ÷2 (4096/rank) | all-reduce #1 |
| DSA q_a, kv_a + norms | replicate | latent row computed on both ranks; the latent cache split by token position (each rank keeps its own tokens' rows, never both; partials exchanged by heads + exact merge) |
| DSA q_b, kv_b (W_UK/W_UV) | by head (32/rank) | absorbed per local head |
| DSA o_proj | input columns ÷2 (8192/rank) | all-reduce #1 |
| indexer projections, gate, ape, k_norm | replicate | pools: split by pool position + exact top-512 merge (= replicated result) |
| routed experts | inter ÷2 (gate/up rows, down columns), all 288 per rank | per-rank combine, all-reduce #2 |
| shared expert | inter ÷2 | added to the rank's routed partial before #2 |
| dense MLP | inter ÷2 (6144/rank) | all-reduce #2 |
| `lm_head` | vocab rows ÷2 | gather / local argmax + merge |
| MTP `eh_proj` | replicate (upstream `nn.Linear`) | rest as the main DSA + MoE |

## Fork vs upstream differences that matter numerically

Model behaviour is upstream's; these are the places where the fork's GB10 path (`F:models/glm5next/nvidia/`, b12x)
computes something different, and what the engine follows.

| point | upstream @ 1b9e16f | fork @ 8244d1c4 (GB10) | engine / reference |
|---|---|---|---|
| MTP input embedding at position 0 | zeroed (`GN:nvidia/ops/fused_eh_norm.py:39-41`) | not zeroed (`F:models/glm5next/nvidia/mtp.py:101-104`) | zeroed |
| mHC mixer input | unrounded post sum at ≤ 32 tokens, bf16 R' above (TileLang) | bf16 R' at every M (b12x `B:norm/mhc/_kernels.py:927-958`) | implementation choice: unrounded for decode/verify, bf16 R' for prefill |
| layer-0 mHC | pre over the 4 expanded copies | b12x pre with `Σ_s fn_s` on e (same math, other fp32 order) | either (same math) |
| MLA KV cache | bf16 (`kv_cache_dtype` auto) | `fp8_ds_mla` required by b12x (`F:v1/attention/backends/mla/b12x_mla_sparse.py:1277-1282`) | engine: `fp8_ds_mla` (Z.ai's Blackwell recipe, `--kv-cache-dtype fp8`): 512 e4m3 + 4 fp32 scales; reference (`tools/ref/glm53f_ref.py`): bf16 latent rows (upstream's `auto`), fp32 softmax |
| indexer scale | `amax · (1/448)` | `amax / 448` | upstream (differs only at exact power-of-two boundaries) |
| indexer logits | `Σ_h w_h relu(q8·k8·sk)` (DeepGEMM) | `sk · Σ_h w_h relu(q8·k8)` (b12x) | same math; any fixed order |
| NVFP4 expert activation scale | one `G₁`, one `G₂` per layer (max over experts; FlashInfer CUTLASS on sm12x) | NVIDIA's recipe (`FORCE_A16` + `W4A16_A4_PREFILL`): prompt rows A4 with one `G₁` per layer (= upstream's) and `G₂` per expert; every other row W4A16, no activation scale (below) | P4004 `moe_dec_a16` (on, the default since 1.5.18): prompt rows A4 with upstream's one `G₁`, one `G₂` per layer, the other rows the recipe's W4A16; P4004 off: upstream's W4A4 every row |
| NVFP4 expert activation precision by row | W4A4 every row | W4A16 for decode / verify / padding rows, W4A4 for prompt-token rows only (the request's rows with `num_computed < prompt_len`); token count does not decide | P4004 (on, default): W4A16 for every step whose iface kind is not PROMPT / LAST, W4A4 for those · P4004 off: W4A4 every row |
| MoE combine | FusedMoE kernel | b12x default `bf16(w·gs)` × bf16 store, atomic sum | `bf16(Σ_k w_k·bf16(y_k))` fp32 sum, fixed order |
| projections | merged q/k/v/b/f_a/g_a GEMM; FP8/Quark MLA in bf16 | split GEMMs by format; ModelOpt formats | ModelOpt formats as the table above (exact dequant) |

### NVFP4 W4A16 decode (NVIDIA's recipe for this checkpoint; engine P4004 `moe_dec_a16`)

The NVIDIA card's serving recipe (`eugr/spark-vllm-docker` @ 622cb106 `glm-5.3-flash.yaml:47-48`) sets
`VLLM_B12X_MOE_FP4_FORCE_A16=1` and `B12X_W4A16_A4_PREFILL=1`. What they select, in the fork @ 8244d1c4 and b12x @
9873d7a3 (`B:` = `flashinfer/experimental/b12x/`):
- `FORCE_A16`: the NVFP4-CSF MoE method runs `use_a16` (`F:model_executor/layers/quantization/nvfp4_csf.py:66`); the
  experts' `input_scale` is not required (`:265-266`) and the quant config is `nvfp4_w4a16_moe_quant_config` with only
  `g1_alphas` / `g2_alphas` = the per-expert `weight_scale_2` (`:363-375`; gate and up must be equal,
  `F:…/utils/nvfp4_csf_utils.py:164-165`). The plan is `ActivationSpec(mode="a16")` with `a16_max_tokens = 0` when A4
  prefill is on (`nvfp4_csf.py:346-356`); b12x replaces the A16 plan's activation scales by ones
  (`B:moe/fused_moe/planning.py:496-502`).
- `W4A16_A4_PREFILL`: b12x keeps the calibrated scales for an A4 prefill path (`B:moe/fused_moe/planning.py:467-495`):
  the FC1 input scale shared, `amin` over experts of `1 / max(gate, up input_scale)` (= upstream's `G₁`), FC2's per
  expert (`B:moe/fused_moe/README.md:14-20`). Which rows take it: the request's prompt rows — `build_moe_prefill_metadata`
  marks, per request with `num_computed_tokens < prompt_len`, the scheduled rows up to the prompt's end
  (`F:utils/b12x.py:332-356`); `get_b12x_a4_prefill_parts` splits the forward into A4 spans (those) and A16 spans (all
  other rows; everything during CUDA-graph capture, i.e. decode / verify graphs: `:301-329`); the MoE applies it per span
  (`F:model_executor/layers/fused_moe/b12x.py:846-852`). "Token count does not select hybrid precision"
  (`B:moe/fused_moe/README.md:36-41`). The MTP drafter's experts run on their own backend (`moe_backend: humming`).

A decode row's expert e on this rank (gate / up rows: this rank's inter half):

```
x   = the bf16 MoE input row, as is (no quantization; input_scale unused)
W   = e2m1 · e4m3[n, k/16]   exact in bf16 (the csf-decoded scale bytes, the same stored weights as W4A4)
g   = (x · W_gateᵀ) · ws2_e,  u = (x · W_upᵀ) · ws2_e        fp32 sums, ws2_e = weight_scale_2 (gate = up)
h   = silu(min(g, 10)) · clamp(u, −10, 10) → bf16            (no NVFP4 h)
y_e = (h · W_downᵀ) · ws2_down,e → bf16
```

b12x's own placement (information, not bits to mirror): the weights decode to bf16 as `e2m1 · 2^-126` × the scale
lifted by `2^119`, the fp32 sum carries `2^-7` and the global scale is applied as `acc · (ws2 · 128)`
(`B:moe/_shared/kernels/w4a16/kernel.py:2620-2623`, `prepare.py:395-408`); the FC1 output is stored bf16, the gate
clamped above and the up to ±limit, `h = bf16(bf16(silu(g)) · bf16(u))` (`kernel.py:7077-7091, 8920-8945`); by default
FC2 multiplies each routed row by `bf16(w · gs)` after its bf16 store (`kernel.py:283-289`). The engine (P4004,
`kernels/moe` kDecA16) reads the stored W4A4 pair fragments a byte at a time into m16n8k16 bf16 fragments (exact,
the same `2^-7` lift), rounds g and u to bf16, h once (`moe.h`), and keeps its fp32 FMA combine. Contradiction with the
fork column above as it stood before 12-12: the recipe's A4 prefill shares the FC1 input scale (only FC2's is per
expert), and its W4A16 decode has no activation scale at all — "per-expert scales" there are only the weights'.

## Reference dumps

`tools/ref/glm53f_ref.py` (one GB10, full weights, formats as labelled — decoder experts W4A4, MTP experts W4A16,
MXFP8 W8A8, FP8 block W8A8 — TP2 rounding emulated: rank partials rounded to bf16 before the sum; `--experts-decode
a16`, the default: the decode passes' decoder experts W4A16 as above, what the engine serves with P4004 on; `a4`:
W4A4 in every pass, for the engine with P4004 off — gate.py refuses a dump of the other form) writes `<work>/dumps/ref/`: `meta.json` (prompt text and ids, generated ids, MTP drafts, notes), `pass00.safetensors`
(64-row prefill, positions 0–63) … `pass08.safetensors` (one decode row each, positions 64–71), `mtp.safetensors`.
Keys per pass: `tokens`, `positions`, `embed`; per layer `L{n}.`: `attn.res` (streams in, [T,4,H]), `attn.post` [T,4],
`attn.comb` [T,4,4] (comb[i][j]), `attn.in`, `attn.out` (after the all-reduce), `ffn.res`, `ffn.post`, `ffn.comb`,
`ffn.in`, `ffn.out`; MoE layers `moe.logits` (fp32), `moe.ids`, `moe.w`, `moe.a13`/`moe.a2` (the layer's max input
scales; G = 1/a). Detail layers 0, 3, 4, 43, 44 add
`kda.{q,k,v,beta_raw,g_raw,g2,conv,core,y,S}` (S = state after the pass), `mla.{q_c,lat,q,q_lat,o_lat,v}`,
`idx.{q8,sq,w,k,gate,logits,nsel,pool_k8,pool_sk}` (e4m3 values as fp32), `moe.{routed_r0,shared_r0}` (rank-0
partials). Then `final.res`, `final.h`, `final.norm`, `logits` (bf16 values as fp32). `mtp.safetensors`:
`step{k}.mtp.{e,u,attn,r,moe,g,logits}`, `step{k}.L45.*`, `drafts`, `share_tokens`.
