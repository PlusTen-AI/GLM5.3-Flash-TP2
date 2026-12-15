# Load plan — GLM-5.3-Flash FP4-Local on two GB10 (TP = 2)

Source: `tools/tensor_table.py` (the table and its summary; the placement rules are its docstring) over
`nvidia/GLM-5.3-Flash-FP4-Local` @ 76348dd: 295,041 tensors, 177.42 GB in 42 files (40 shards,
`model-inputscales.safetensors`, `tensors/native-QB.safetensors` (bf16 KDA b/f/g, DSA kv_b, indexer)). GiB = 2^30.

## What a rank holds

Both ranks hold the same amounts (every split is a half; nothing is rank-owned). "kept" = resident after load;
"read" = bytes read from the files (csf planes are read whole on both ranks, then decoded and halved).

```
block          formats                      stored   kept a rank   read a rank   placement
expert         nvfp4_csf  (42 layers)      151.36        79.74          80.49   intermediate halved (gate/up rows, down cols)
  · weights    E2M1 packed                 141.75        70.88          70.88
  · scales     csf → E4M3 [N, K/16]          9.61         8.86           9.61   decoded at load (csf.h), csf staging freed
kda            mxfp8 · bf16 · fp32 (34)      4.61         2.34           2.34   heads 32/64; f_a, g_a, o_norm replicated
mtp_expert     nvfp4_w4a16 (layer 45)        3.80         1.90           1.90   as expert (plain E4M3 scales, no csf)
dsa            fp8_pb · bf16 (11)            1.38         0.73           0.73   q_b/kv_b heads 32/64, o in-split; q_a/kv_a rep
embed          bf16                          1.18         0.59           0.59   vocab half (77,440 rows)
shared         fp8_pb (42)                   0.98         0.49           0.49   intermediate halved
lm_head        mxfp8                         0.61         0.30           0.30   vocab half
dense          mxfp8 (layers 0–2)            0.44         0.22           0.22   intermediate 6144 a rank
indexer        bf16 (11)                     0.15         0.15           0.15   replicated
router · mhc · norms                         0.16         0.16           0.16   replicated
mtp (head, dsa, shared, indexer, router)     0.21         0.15           0.15   eh_proj (64 MiB) replicated, rest as above
visual         nvfp4_w4a16 · mxfp8 · bf16    0.36      0.36 / 0       0.36 / 0   rank 0 only (own:0, model/vision.h)
expert input_scale (36,288 fp32 scalars)     0.00      0.00           0.00   replicated (W4A4 activation scales)
total                                      165.24        86.76          87.52   (rank 0 + the tower: 87.13 kept, 87.88 read)
```

A layer a rank: KDA + MoE 2,030 MiB (experts 1,944 · KDA 70.4 · shared 12 · router 2.3 · mHC 1.5), DSA + MoE
2,042 MiB (DSA 68 · indexer 14.3), dense layer 0 146 MiB, MTP layer 2,092 MiB.

Load: 87.5 GiB read a rank at ~5 GB/s ≈ 19 s (16 threads, `Weights::read_many`), the page cache dropped after.
csf decode: 0.52 ms a whole plane on one thread (measured, A, layer 10 expert 0); a rank decodes 36,288 half planes
(~0.3 ms each) ≈ 11 s on one thread, ≈ 1 s on 16 (`csf_load_many`).

## Copies beyond the checkpoint's bytes

| copy | a rank | status |
|---|---:|---|
| csf → in-kernel 4-bit scale records (routed experts, P1200 moe_scale4, session 2) | experts 1,898 → 1,809 MiB a layer: −3.7 GiB a rank vs the load-time E4M3 expansion (escapes 0.29 %, whole-chunk fallback 0.31 % over 72 planes) | done 11-30 (P1200 on; P1200 off = the E4M3 expansion) |
| 12-bit copies of bf16 linears (base P013 / P098): KDA b/f_a/f_b/g_a/g_b 145 MiB, indexer wq_b/wk/weights_proj 146 MiB, DSA kv_b 176 MiB, MTP eh_proj 64 MiB (0.52 GiB) | −0.13 GiB with P098 (12-bit only, lossless, checked at upload) | planned where the kernel reads them as a Lin (kv_b only if MLA keeps it a Lin; absorbed W_UK/W_UV are bmm operands) |
| MTP kv_b_proj → bf16 (layer 45 only; the 11 main DSA layers' kv_b is bf16 in the checkpoint): MXFP8 [32768, 512], E8M0 per 32 → bf16(fp32(e4m3) · 2^(s−127)) as upstream's scaled_dequantize, exact (a power-of-two scale on 3 mantissa bits fits bf16), so the same MLA kernels run it | +7.75 MiB (bf16 half 16 MiB replaces the MXFP8 half 8 + 0.25 MiB) | planned (agent mla) |
| draft lm_head NVFP4 (MTP draft passes only; official `VLLM_MTP_NVFP4_LM_HEAD`, Qwen P801) | +0.17 GiB (151 MiB codes + 19 MiB scales) | planned for the drafter; target head and accept test unchanged |
| DFlash2 drafter beside the MTP (model/dflash, P3301 dflash2; EngineCfg::drafter = dflash runs it alone; incoai/GLM-5.3-Flash-DFlash2 bf16 beside the checkpoint, own loader): layers split by heads / intermediate, fc by output columns, convs / selector codebooks replicated, all bf16 linears 12-bit (P013 / P098, lossless), the NVFP4 head copy | 1.14 GiB (P3300 NVFP4 layer copies +0.27) + work 0.11 + the target's aux rows 40 KiB a row of a step (0.31 GiB at 8192 rows) + its ring 21.3 MiB a slot (state kind: 2,176 positions × 2 KiB × 5 layers) — vs the MTP's 2.17 GiB + 0.06 | made 11-30 session 2 (agent dflash); on by default since 12-12 (P3301: loaded when its files are on every rank, the drafter chosen a round by P3302 / P3309 / P3310) |
| fusions at upload: KDA q‖k‖v (MXFP8) and b‖f_a‖g_a (bf16), DSA q_a‖kv_a (FP8 blocks), expert gate‖up, kernel tile layouts | 0 (re-laid, not copied) | per family agent |
| vision tower (rank 0) | 0.36 GiB weights as stored (MXFP8 attention via kernels/gemm, NVFP4 MLP / merger re-laid for kernels/vision, bf16 patch embed with K padded 1176 → 1216, downsample re-laid) + workspaces at 32,768 patches a call ≈ 0.6 GiB (residual / norm / q‖k‖v rows 10 KiB a patch, MLP rows 64 MiB, embedding out 64 MiB, the step's staging 64 MiB, MXFP8 act quant) | loaded (rank 1: 0) — the workspaces could alias the prefill activations (the tower runs between steps): −0.5 GiB |

Net with the planned copies: **≈ 86.8 GiB a rank** (rank 0 + the vision tower ≈ 0.36 + 0.6 workspaces).

## Cache bytes

**Growing, per token** (DSA layers 3, 7, …, 43 and the MTP layer 45 = 12 layers):
- MLA latent row, FP8 KV (`fp8_ds_mla`, Z.ai's Blackwell recipe, the served cache): 512 e4m3 + 4 fp32 scales = 528 B
  a layer (NoPE: no rope part).
- Indexer pooled key: one per 4 tokens, 128 fp8 + 4 B ue8m0 scale = 132 B (upstream vLLM 1b9e16f
  `glm5next/common/attention.py`: head_dim + head_dim / 128 × 4; the fp8 key is the indexer's own arithmetic, q is
  FWHT-rotated and fp8 too — not the KV format) = 33 B a token a layer.
- Total 561 B a layer, **6,732 B a token over the pair**. Split by position (HY4's scheme: a 256-token page lives
  on one rank; the brief's position-split selection): **3,366 B a token a rank** (server/model.py TOKEN_BYTES), a 1M
  request (1,048,576) = **3.29 GiB a rank**. Replicated instead: 6,732 B, 6.57 GiB a rank.
- (A bf16 latent row would be 1,024 B a layer: 6,342 B a token a rank split, 6.19 GiB at 1M; bf16 pooled keys would be
  64 B a token a layer: 3,552 B a token a rank split with FP8 latent rows.)

**Fixed, per sequence a rank** (34 KDA layers, 32 heads a rank):
- S: 32 × 128 × 128 × fp32 = 2 MiB a layer → 68 MiB.
- Short conv (q, k, v; kernel 4): 3 × 4,096 channels × (3 + drafts) columns × bf16 = 72 KiB a layer at 0 drafts
  (+24 KiB a draft) → 2.4 MiB (+0.8 a draft).
- ≈ **70.4 MiB a sequence a rank**; verify keeps no per-draft S (replay of the kept rows at commit, Qwen P2504);
  pending rows ~0.1 MiB. A prefix checkpoint costs the same 70.4 MiB from the pool. 16 slots: 1.10 GiB.
- Open indexer pool (≤ 3 tokens) and the MTP's carried hidden row: < 1 MiB a sequence.

## 1M context on a 128 GB GB10

```
a node (the one with less free decides)                         GiB
free before start (B measured: MemAvailable 118.5, MemTotal 123.2)  118.0
weights + planned copies                                          −86.8
runtime reserve (estimate, below)                                  −5.1
memory_free_gib (serve.toml default; 12 since 11-30)                −12.0
KV pool                                                            ≈ 11.1
```

Runtime reserve (estimate; to be replaced by `engine/tests/mem_report.py` at the first start): CUDA context + engine
module 0.7 · prefill workspaces at 8,192-row chunks (MoE gate/up/down rows, KDA chunk tensors, MLA / indexer tiles)
2.5 · step graphs (LRU 256) 0.4 · RDMA staging 0.3 · logit rows (128 × 77,440 fp32) + sampling + draft 0.1 · KDA
state of 16 slots 1.1 → **≈ 5.1 GiB** (ERNIE measured ~2.3 GiB at load with 4 slots; mem_report's default is 4.0).

- Position-split caches (FP8 KV): **a 1M request fits** — 3.29 GiB of an ≈ 11.1 GiB pool, ≈ 3.5M tokens in the pool
  (one 1M request + ~2.5M), prefix checkpoints from what is left.
- Replicated caches: 6.57 GiB a 1M request — fits too, at half the pool's tokens (≈ 1.8M).
- The node with less free memory at start sizes the pool (both hold their halves of the same positions): each GiB less
  there is ~320K tokens less at FP8 KV (3,366 B a token a node).
