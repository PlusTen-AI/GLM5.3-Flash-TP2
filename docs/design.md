# Engine design — GLM-5.3-Flash on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's own, natively

| tensors | stored | how they run |
|---|---|---|
| KDA q / k / v / o, dense MLP (layers 0–2), lm_head | MXFP8: e4m3 + UE8M0 per 32 along K | `kernels/gemm`: the activation → MXFP8 per token and 32-block (vLLM's torch rule), `mma.sync kind::mxf8f6f4.block_scale` e4m3 × e4m3 with both UE8M0 scales, fp32 sums |
| DSA q_a / kv_a / q_b / o, shared experts (3–44) | FP8 e4m3, fp32 scales per 128 × 128 block (`FP8_PB_WO`) | `kernels/gemm`: the activation → e4m3 per token and 128-group (`s = amax / 448`, fp32), an e4m3 MMA chain a 128-k group, `fma(group, s_x · s_w, acc)` in fp32 |
| routed experts (layers 3–44) | NVFP4: e2m1 + E4M3 per 16 (csf_32x2_v1 compressed) + an fp32 global scale | `kernels/moe`: router fp32 (sigmoid + bias, top-8, lower id on ties, renorm × 2.5); prompt rows W4A4: the activation → NVFP4 once a token with one global scale a layer for gate/up and one for down (vLLM's GB10 form), `kind::mxf4nvf4` e2m1 × e2m1; decode / verify / forced-token rows W4A16 (P4004, on: NVIDIA's recipe for this checkpoint — bf16 activations, the same stored experts read as exact bf16, fp32 sums × the global scale); SwiGLU clamped at 10; combine `bf16(Σ_k w_k · y_k)` of the bf16 `y_k` as one fp32 FMA chain in expert-id order; P1200 reads the scales compressed |
| MTP experts (layer 45), vision MLP and merger | NVFP4 (plain E4M3 scales), W4A16 | `kernels/moe` / `kernels/vision`: bf16 activations, the weights exact in bf16 |
| MLA latent cache (11 DSA layers + the MTP's) | FP8 `fp8_ds_mla`: 512 e4m3 + 4 fp32 scales a row (Z.ai's Blackwell serving format; the writer bitwise vLLM's) | `kernels/mla`: decode / verify read the rows back exactly and run bf16 Q / P MMAs; prefill runs FP8 Q / P as FlashInfer's `sparse_mla_sm120` (the prefill rule); fp32 softmax and partials |
| indexer keys and queries | e4m3 with power-of-two scales after the 128-point Hadamard; keys pooled 4 tokens to one | `kernels/indexer`: pooled keys and query rows bit-identical to vLLM's Triton kernels; e4m3 MMA scores with fp32 head weights, exact top-512 pools (higher score, then lower pool), the open tail always kept |
| KDA state | S fp32 [128 × 128] a head, short-conv history bf16 | `kernels/kda`: the gate `−5 · σ(exp(A) · (g + dt_bias))`, the delta rule token by token at decode, FlashKDA's chunk-16 form in prefill, the gated RMSNorm out |
| mHC mixers | `fn` bf16 used as fp32, base and scale fp32 | `kernels/mhc`: fp32 FMAs in one fixed order, Sinkhorn 20, post fused with the next pre; decode mixes from the unrounded post sum, prefill from the bf16 streams (vLLM's switch at 32 tokens, here by step kind) |
| bf16 tensors (KDA b / f / g low-rank, kv_b, indexer projections, router, embedding, norms, eh_proj, vision rest) | bf16 | `kernels/linear` (bf16 MMA, fp32 accumulate; P013 / P770: a lossless 12-bit copy for decode) |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (K splits by shape only, fixed attention key chunks, no float atomics). Decode, verify
rows, copy rounds and cache reuse therefore give the same bits for the same token. Prefill kernels may sum in their
own order (the FP8 Q / P attention, the V-space merge of the attention partials): the same rounding points,
deterministic, batch- and chunk-size-invariant, but not decode's last bits; they are held to the reference gate
instead (below). Every step carries its kind (prefill chunk, or decode / verify / draft), and the kind, not M alone,
chooses the kernels.

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement (a TSV the loader reads: file, dtype, shape,
offset, `tp` rule — `rep`, `own:k`, `d<k>`, `heads:…`, `rng:…`, `skip`; see `engine/src/core/weights.h`);
`engine/src/model/layer.cc` the op table of each layer kind, `engine/src/model/model.cc` the step.

- **KDA** (34 layers): q / k / v / b / f_b / g_b, the convs, A_log and dt_bias split by heads (32 of 64 a rank);
  f_a / g_a (the rank-128 low-rank inputs) and o_norm replicated; o_proj in-split → bf16 all-reduce. Each rank keeps
  its heads' state.
- **DSA** (11 layers + the MTP's): q_a / kv_a and their norms replicated; the FP8 latent rows and the indexer's pooled
  keys **split by position** — token t lives on rank `(t >> 8) & 1` (256-token pages alternate). The indexer's
  projections are replicated; each rank pools and scores its own pools, keeps its local top-512, the candidate lists
  are all-gathered and merged to the same global list on both ranks. Attention: each rank attends with all 64 heads
  over its own positions (fp32 partials m, l, o). Decode: each rank absorbs its 32 heads' query (W_UK) and the rows
  ride the candidates' all-gather (P4000); the partials are exchanged and merged exactly, then W_UV and o_proj for its
  32 heads → bf16 partial → all-reduce. Prefill: the absorbed query of all 64 heads from q_b and kv_b whole (P2015), the
  partials taken through W_UV first and exchanged in V space (16 KiB a row).
- **MoE** (layers 3–44): router and bias replicated; every routed expert's intermediate halved (1024 of 2048 a rank:
  each rank reads half of each selected expert), the shared expert likewise. Per rank
  `bf16(shared partial + bf16(Σ_k w_k · y_k))`, one bf16 all-reduce (in prefill lanes: a reduce-scatter into the
  sequence-parallel mHC boundary, P673).
- **Dense MLP** (layers 0–2): intermediate 6144 a rank, down in-split.
- **mHC**, norms: replicated on identical reduced activations (in prefill lanes: sequence-parallel, P261).
- **Vision tower**: rank 0 only; rank 1 writes zeros into those prompt rows of its embedding partial, and the bf16
  all-reduce gives them exactly.
- **lm_head** split by vocabulary (77,440 a rank), fp32 logits all-gathered · **embedding** split by vocabulary,
  all-reduced (exact: one non-zero).

Every all-reduce of bf16 partials is `bf16(a + b)`, a two-rank sum without order. Collectives a decode step: 114
(KDA layers 2, DSA layers 4: the candidates with the absorbed query, the attention partials, o_proj, the MLP; the
embedding; the logits); over P001's dual-rail RDMA (NCCL with the patch off — the same sums).

Memory per rank: ~87 GiB of weights and the engine's copies ([load_plan.md](../engine/src/model/load_plan.md); rank 0
also the vision tower, 0.36 GiB + workspaces; the DFlash2 drafter 1.41 GiB a rank + 0.31 GiB of context rows). Growing caches per token on one rank: 3,366 B (12 layers' FP8 latent
rows 528 B and pooled keys 132 B per 4 tokens, halved by the position split); fixed per slot: the KDA state, 70.4 MiB,
and its verify records, ~38 MiB.

## The two ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (head) serves HTTP and runs
  the scheduler, rank 1 (worker) replays rank 0's engine calls. Both load the engine with the same settings, so the
  TP2 collectives pair up. The server calls the engine through a fixed interface ([iface.md](iface.md): `init(cfg)` →
  the engine's facts; every step names its kind, and the binding's table picks the kernels). The common layer also
  runs more than two nodes as a ring (`cluster.world` > 2); this model's engine is built for two
  (`server/model.py` WORLDS).
- **Command link** (`server/link.py`): one TCP connection over the CX7 address. At start both ranks compare a digest
  of settings, engine switches (`G53_PATCHES`, …) and sources and refuse to run if they differ. Rank 0's engine calls
  go through a mirror that sends each call to rank 1 before running it locally; reads that change nothing (peeks)
  skip the link. If either side goes away, the other fails its running requests and leaves; both ranks go down.
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, which
  is the only thread that calls the engine. Image and video requests are fetched and prepared in a 2-thread pool,
  off the event loop.
- **Chat side** (`server/chat.py`, the common chat front; `server/chat_model.py` and `server/proto/`, GLM's part — the
  common `server/proto/glm47.py`, GLM-5.3's too):
  the chat template rendered with client text marked (so client text never becomes a control token), effort /
  thinking decisions, incremental detokenizing, the reasoning / tool-call parser on token ids. The template is the
  checkpoint's file; its markers are `<think>` / `</think>` and `<tool_call>` name `<arg_key>` k `</arg_key>`
  `<arg_value>` v `</arg_value>` `</tool_call>`, parsed as vLLM's glm47 parsers do, the values typed by the tool's
  schema — with three rules of `chat_model.Parser`: the argument tags count only as tokens, a call left open at the
  reply's end drops the reply's calls (only the text before them), a call vLLM would run with an argument lost or
  empty gives the reply as written (no calls).
- **Media** (`server/media.py`): images and video to the tower's patch bytes and the prompt's placeholders, by the
  rules of smg's `llm-multimodal` (the frontend vLLM runs for this model); video frames decoded on NVDEC at 2 fps.
- **Model hooks** (`server/model.py`, `serve.model.toml`): what the server needs from the model (limits, memory
  estimate, the vision tower's init, the drafter and its draft count, the model's setting defaults) — the rest of the
  server is model-independent, the same in the other engines of the common layer.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`, 1 … 16): each running request holds one; prompts are read in `server.chunk`-row prefill
  chunks (while others decode, in `decode_chunk` pieces of 4,096 rows with `decode_rounds` 1 decode round after each;
  long prompts fewest rows left first, `prefill_shortest` 4); prompts read together share a call
  (`server.prefill_pack`: the fills of several sequences in one step, their last rows in one step that runs each
  sequence's rows on the kernels it gets alone); a prompt's images run through the tower before the chunk that holds
  them.
- Decode is a speculative round over every decoding sequence: the drafts for each (made at the end of the previous
  round) are verified in one target step, the accepted tokens plus the target's own next one are emitted, the caches
  roll back to the accepted length, and the next drafts are made. Greedy requests get plain decoding's tokens, sampled
  ones the same distribution (acceptance with the request's own sampling, penalties and seed).
- Forced tokens (thinking budget, loop guard, tool_choice forcing) replace the last token (`spec_last`): that
  sequence's drafts are dropped and its next round verifies none.
- Verify lengths: every draft made (the base). How many are made is the drafter's: P684 (below).
- `/metrics` speculative counters (vLLM's names, also per draft position) count the scheduler's rounds; the warm-up
  is not in them.

## Caches and the KV pool

- The growing caches are virtual ranges reserved up front (context positions a slot) with physical 2 MiB chunks of
  P125's `kv_pool` (`engine/src/core/kv_pool.*`, CUDA VMM) mapped as a sequence grows and given back at a reset, a
  restore or a shrink; kernels see ordinary contiguous arrays, or pages through a page table for the position-split
  kinds. `engine/src/core/cache.h` declares the kinds — positional rows (the latent rows, split by page), pooled rows
  (one indexer key per 4 tokens, split likewise), state blobs — and counts them for the server's admission
  (`server/kvguard.py`).
- What only moves forward: each KDA layer's state S and short-conv history, and each DSA layer's ring of the last raw
  indexer keys (the open pool's members) with the open pool row. P146 prefix checkpoints copy exactly those, one size
  for any history, in buffers all slots share (least recently used first); a prompt that leaves a slot's history
  part-way restores the longest checkpoint below the common prefix (not at it: the MTP's row there holds the
  history's next token, not the prompt's), and a free slot takes over a busy slot's checkpoint with the caches below
  it shared (the same memory mapped twice).
- Rollback after a verify: positional rows need nothing — the next step rewrites every rejected position before
  reading it. The KDA state is not written per draft: a verify keeps per-row records (room for 16 rows a sequence; a verify step is at most 13), the
  commit stores how many rows were kept, and the state's next use replays them first — bitwise plain decoding's state.

## Speculative decoding (`engine/src/model/mtp.cc`)

- **Drafter**: the checkpoint's MTP layer 45 (an eh_proj over [embedding ‖ the target's final-norm hidden], a DSA
  layer with its own latent cache and indexer on the position split, an MoE with W4A16 experts, shared_head.norm),
  the target's embedding and an NVFP4 copy of the lm_head for the draft logits (P801; verification keeps the
  checkpoint's head). Step 0 runs over a sequence's new rows (the prompt's, or a round's kept rows) and selects the
  token list; drafts 2 … 5 are chained on it (vLLM's index sharing) and write no rows. A sampling request's drafts are
  drawn with its own temperature / top-k / top-p / min-p and seed, and those q rows go to the acceptance; greedy
  drafts are argmax. The drafting is a CUDA graph in two parts (P752).
- **Drafts a round** (P684 `spec_adapt`, `core/spec.h` SpecRule): a one-sequence round drafts j + 1 only while
  Π_{i≤j} q_i(d_i) ≥ 0.56 / 0.61 / 0.58 / 0.59, up to the MTP's 5 (`server/model.py` MTP_DRAFTS); the first round
  after a prompt drafts 2. A round of more sequences (P3310 `pick_shared`; off: 2 each) drafts its MTP sequences in
  one chain program of 2 … 5 drafts (from the sequences' kept counts of earlier rounds) and cuts each sequence's
  drafts by the same rule and thresholds. The decision for a draft never reads that draft, so the output distribution is
  unchanged. A greedy request (temperature 0) takes the same rule (P809 `spec_greedy`; off: a fixed 2): its drafts
  are the MTP's argmax tokens, each with the MTP's own probability of it at temperature 1 as q_i, against the greedy
  thresholds `SpecRule::thg` — any verified length gives plain decoding's tokens, so only the rows a round verifies
  change.
- **Verify**: one target step over `[last, d_0 … d_k]` of every sequence (all logits); accept with `spec_accept`
  (`kernels/sample`) and the drafts' q (accept with p(d) / q(d), else resample from the residual; P016 block
  verification for T > 0, the same distribution; greedy requests: argmax matching).
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history
  verifies the tokens that followed that text there in place of the drafter's (up to `copy_rows` 13 rows: what the
  indexer's ring lets a verify step roll back — 16 positions less an open pool's 3 earlier members); each verify row
  is drawn as plain decoding draws it, so the reply is the one it gets without copying; a wrong copy only costs rows.
  In a round of several requests (`decode.copy_shared`, on; the binding's `spec_round_copy`) each request whose reply
  repeats its history is offered its copy the same way, cut to min(12, the logit rows / the round's requests − 1)
  tokens (8 slots: 12 at 4 requests, 7 at 8), and verified in that round beside the others' drafts: a copied token is
  a one-token greedy draft (q one-hot), so greedy replies keep plain decoding's tokens and sampled ones its
  distribution. Such a round is not booked as the sequence's drafter round (`Engine::copy_round`: the chooser's
  windows and counters skip it).
- **DFlash2** (`engine/src/model/dflash.cc`, `dfl_pick.cc`; patches 3301 `dflash2`, 3302 `draft_pick`, 3309
  `pick_every`, 3310 `pick_shared`, 3303 `dflash_rule`, 3300 `dflash_w4`): `incoai/GLM-5.3-Flash-DFlash2`, a block
  drafter over the target's hidden rows (the
  mean of the four mHC streams entering layers 6, 15, 25, 34, 43): one forward gives 7 drafts — the anchor and 7 mask
  rows through 5 layers, the target's head on the mask rows, each rank's top 16 merged, the selector's walk. It is
  loaded beside the MTP when its files are on both nodes (`./start.sh download` fetches them; without them the engine
  starts with the MTP alone and says so), its layers read as NVFP4 copies. **Which drafter a round** (P3309, one
  rule at every temperature): every request, greedy or sampled, is drafted by one of the two, chosen from its own
  rounds — per sequence and drafter decayed windows of tokens and verify rows, the drafter with the most expected
  tokens per table ms (the verify widths by rows + the drafting) taken when ahead by 5 % (`dfl_pick.cc` PickN; no
  clock, so both ranks and every replay choose alike). It starts on the MTP; the block drafter is probed (4 rounds)
  only after 2 saturated MTP rounds (the whole chain verified and accepted: the only rounds a longer block adds to),
  at most one probe every 8 … 32 rounds, and is taken only right after its probe; on the block drafter the MTP is
  probed every 32 … 128 rounds. **A round of several requests** (P3310) takes one drafter for all its sequences — the
  one with the most expected tokens per table ms of the whole round (all rows' verify + the block's batched forward,
  or + the MTP chain to its sequences' longest), changed only when ahead by 5 %; a sequence's probe due makes the
  whole round probe, so no round pays both drafters. With both off, only greedy requests decoding alone are the
  chooser's (`core/spec.h` SpecPick). The drafter that does not draft a round is kept current: the MTP's caches take
  a DFlash2 round's kept rows; the block drafter's context rows of an MTP round are set aside (≤ 256 rows a slot) and
  written when it next drafts.
  **Its verify rows**: the block is one forward whatever is verified, so only the rows are chosen — the same stopping
  rule as the MTP's, on the walk's own probability of each draft it took (thresholds 0.45 0.42 0.40 0.39 0.39 0.38
  from its measured greedy rates). Any choice is exact: the target verifies every draft with the q it came from.
  DRAFTER `"dflash"` runs it alone.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `gemm` | MXFP8 and FP8-block linears: one skeleton (decode, mid and prefill tiles, K splits by shape, fused activation quantization, SwiGLU epilogues) × the format's tile load and scales |
| `moe` | router + top-8, NVFP4 experts (W4A4 for prompt rows, W4A16 for decode / verify rows: P4004; decode and mid rows as two persistent launches — the routing, launched before the shared expert, then the experts and the combine: P2609; 128-row prefill tiles P2707), W4A16 for the MTP, compressed scales (P1200), combine in expert-id order — the decode tail and plan, the prefill routing and plan and the router from the common `kernels/moe_common/glm.cuh` (shared with GLM-5.3) |
| `mla` | absorb (W_UK), sparse attention over the FP8 cache (bf16 Q / P at decode P2017, FP8 Q / P in prefill P2018–P2019; the other form a kind by P2035 / P2036, off), partial merge, W_UV |
| `indexer` | head weights, query rotation, LayerNorm + pooling + ring, e4m3 scores, exact top-512 selection (long-context decode P2108–P2112, prefill P2110 / P2113), the two-rank merge (P2111) — the selection kernels, the e4m3 score kernels and the head weights from the common `kernels/idxsel` (`score.cuh`, shared with GLM-5.3) |
| `kda` | the KDA core: decode / verify recurrence with records, the chunked prefill core (warp-specialized P2500 / P2502), snapshots |
| `mhc` | the mHC boundary (post + pre fused, Sinkhorn), decode and prefill kinds (P2407 / P2408) |
| `vision` | the tower's W4A16 and bf16 GEMM epilogues, bidirectional varlen attention, q / k norms and 2-D RoPE, the merger |
| `dhead`, `dflash` | the drafters' glue kernels and draft rows (MTP; DFlash2) |
| `sample` | sampling (temperature, top-k / top-p / min-p, penalties, seeds), `spec_accept` (P016 block verification) |
| `linear`, `glue` | bf16 linears (decode and prefill paths, P013 12-bit copy, grouped parts P670 / P671), norms and small glue |
| `comm` | the dual-rail RDMA collectives (P001 all-reduce, P076 all-gather; CPU proxy, no SMs) |
| `misc` | small kernels, decode PDL (P380), paced L2 prefetch under the collectives (P350) |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant (`kernels/<family>/pNNN_<name>.cu(h)` or a branch in the step assembly) and has an off
switch: `[patches] name = false` in `serve.local.toml`, or `G53_PATCHES="+name,-name"`. A patch that changes
arithmetic must give the base's bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py): a long prefill,
prefill chunks, decode, multi-row and mixed-slot steps, drafts and verify rows, copy rounds, checkpoint restores, all
with the patch off against on). Patches that change only the drafts, who makes them or how many are made (P801, P684, P809, P3300–P3303) keep the
output distribution; their drafts differ by design. A prefill kernel under the prefill rule passes the reference gate
instead. Numbers are one list across the plus engines (common 1–999, formats 1000s, blocks 2000s, drafters 3000s, model-only
4000s); patches.def keeps each renumbered line's earlier number.

The layer program (`engine/src/core/program.*`, the op table in `engine/src/model/layer.cc`) derives the schedules
from what each op reads and writes — side streams, the L2 prefetch lists, graph parts, prefill lanes and their
sequence-parallel ops — moving calls only, so each derived plan is bitwise the eager order.

## Communication (`engine/src/core/comm.*`, `engine/src/kernels/comm`)

- The link is found at every start (`server/settings.py probe`): the route to `cluster.worker_addr` gives the
  interface, the address, the RDMA device and its RoCE v2 GID; the other half of the same CX7 port is the second rail.
- P001 `rdma_ar`: every all-reduce (bf16 and fp32) as one-sided RDMA WRITEs over both rails with a CPU proxy, no SMs
  used; small calls in a low-latency path, large ones chunked through a pinned staging region (P079, P131 copy
  engines). P076 all-gathers on the same transport. NCCL is the fallback with the patch off — the same sums.
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260).

## Numerics against the reference

The reference is vLLM main @ `1b9e16f` (Z.ai's `vllm/models/glm5next`) on the checkpoint's weights in their own
formats, written out in plain PyTorch with TP2's rounding emulated ([tools/ref/glm53f_ref.py](../tools/ref/glm53f_ref.py);
vLLM's fused kernels for KDA decode, mHC and the MoE backends need cc 10 and do not run on GB10). The checkpoint's
formats are applied as NVIDIA's GB10 stack applies them (`local-inference-lab/vllm` @ `8244d1c4`, b12x). The rounding
points follow it ([model.md](model.md)): bf16 activations between blocks and bf16 all-reduces, the fp32 mHC mixer and
router, the formats' activation quantization (MXFP8 per 32, FP8 per 128-group, NVFP4 per 16 with one global scale a
layer), e4m3 indexer keys and queries. Where the engine differs, on purpose:

- the MLA latent cache is FP8 (`fp8_ds_mla`, Z.ai's Blackwell serving format, `--kv-cache-dtype fp8`); the reference
  keeps bf16 rows;
- MXFP8 activation scales by vLLM's torch rule (on GB10 vLLM calls FlashInfer's `mxfp8_quantize`, which may choose
  differently exactly at power-of-two amax edges);
- indexer ties are broken by lower pool, the MoE's by lower expert id (vLLM's top-k leaves the order open);
- the MoE combine is one fp32 FMA chain over the row's 8 experts in id order, rounded once (no atomics);
- prefill kernels under the prefill rule sum in their own order.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) compares the engine with the reference layer by layer and
by final logits (KL, top-1) and the greedy tokens, and requires the noise floor two lossless implementations show
against each other (the formats' activation quantization amplifies small differences, layer by layer). The vision
tower is compared with vLLM's own module ([tools/ref/glm53f_vision_ref.py](../tools/ref/glm53f_vision_ref.py)).

## Phases

1. **Runs and answers correctly** — every kernel in its native format, one stream, plain collectives. One gate: the
   engine against the reference forward ([tools/ref/glm53f_ref.py](../tools/ref/glm53f_ref.py), written from vLLM's
   code) layer by layer, prefill and the cached decode path ([engine/tests/gate.py](../engine/tests/gate.py)); the
   MTP's drafts against the reference's ([engine/tests/test_mtp.py](../engine/tests/test_mtp.py)).
2. **Speed** — measured first ([engine/tests/step_prof.py](../engine/tests/step_prof.py)), then patches that keep
   the bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py)).
