# Engine design — <Model> on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's own, natively

| tensors | stored | how they run |
|---|---|---|
| <the large linears> | <format, bits> | `kernels/<family>`: <decode, MMA shape, the format's rounding point> |
| <routed experts, if any> | <format> | `kernels/<family>`: <router, top-k and tie rule, combine order> |
| <attention / cache tensors> | <dtype> | `kernels/<family>`: <score / softmax / P·V precisions> |
| bf16 tensors (norms, …) | bf16 | `kernels/linear` (bf16 MMA, fp32 accumulate; P013: a lossless 12-bit copy for decode) |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (K splits by shape only, fixed attention key chunks, no float atomics). Decode, verify
rows, copy rounds and cache reuse therefore give the same bits for the same token. Prefill kernels may sum in their
own order: the same rounding points, deterministic, batch- and chunk-size-invariant, but not decode's last bits; they
are held to the reference gate instead (below).

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement (a TSV the loader reads: file, dtype, shape,
offset, `tp` rule — `rep`, `own:k`, `d<k>`, `heads:…`, `rng:…`, `skip`; see `engine/src/core/weights.h`);
`engine/src/model/model.cc` the step.

- <Each block of the model: what is split (heads, intermediate, positions, vocabulary), what is replicated, and the
  collectives it needs.>
- **lm_head** <split by vocabulary, fp32 logits all-gathered> · **embedding** <replicated / split>.

Every all-reduce of bf16 partials is `bf16(a + b)` <followed by the norm the reference fuses with it>. Collectives a
layer: <counts>; over P001's dual-rail RDMA (NCCL with the patch off — the same sums).

Memory per rank: <N> GiB of weights. Growing caches per token on one rank: <N> B; fixed per slot: <N> B.

## The two ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (head) serves HTTP and runs
  the scheduler, rank 1 (worker) replays rank 0's engine calls. Both load the engine with the same settings, so the
  TP2 collectives pair up.
- **Command link** (`server/link.py`): one TCP connection over the CX7 address. At start both ranks compare a digest
  of settings, engine switches (`G53_PATCHES`, …) and sources and refuse to run if they differ. Rank 0's engine calls
  go through a mirror that sends each call to rank 1 before running it locally; reads that change nothing (peeks)
  skip the link. If either side goes away, the other fails its running requests and leaves; both ranks go down.
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, which
  is the only thread that calls the engine.
- **Chat side** (`server/chat.py`, `server/proto/`): the chat template rendered with client text marked (so client
  text never becomes a control token), effort / thinking decisions, incremental detokenizing, the reasoning /
  tool-call parser on token ids. <The model's template, markers and tool grammar.>
- **Model hooks** (`server/model.py`): what the server needs from the model (limits, memory estimate, extra engine
  init, the drafter's init) — the rest of the server is model-independent.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`): each running request holds one; prompts are read in `server.chunk`-row prefill chunks
  (optionally in `decode_chunk` pieces between decode rounds), one prompt at a time.
- Decode is a speculative round over every decoding sequence: the drafts for each (made at the end of the previous
  round) are verified in one target step, the accepted tokens plus the target's own next one are emitted, the caches
  roll back to the accepted length, and the next drafts are made. Greedy requests get plain decoding's tokens, sampled
  ones the same distribution (acceptance with the request's own sampling, penalties and seed).
- Forced tokens (thinking budget, loop guard, tool_choice forcing) replace the last token (`spec_last`): that
  sequence's drafts are dropped and its next round verifies none.
- Verify lengths: every draft (the base), or P230 `verify_cost` — the drafts with the most expected tokens per ms
  over the round (`decode.verify_ms` / `draft_ms`); a prefix of the drafts is standard speculative verification too.
- `/metrics` speculative counters (vLLM's names) count the scheduler's rounds; the warm-up is not in them.

## Caches and the KV pool

- The growing caches live in `cudaMallocManaged` arrays (preferred location + accessed by the GPU: large
  `cudaMalloc` / VMM buffers hit GB10's address-translation cliff on random gathers), context positions a slot,
  pages taken as rows are written. P125 `kv_pool` (`engine/src/core/kv_pool.*`) counts them in 2 MiB chunks
  (`kv_need` / `kv_held` / `kv_free`, the server's admission in `server/kvguard.py`) and a reset or rollback discards
  a slot's pages above its new length (`cudaMemDiscardBatchAsync`).
- What only moves forward: <the model's state that cannot step back (rings, windows, recurrent state)>. P146 prefix
  checkpoints copy exactly that, one size for any history; a prompt that leaves a slot's history part-way restores the
  longest checkpoint at or below the common prefix.
- Rollback after a verify: only the history shrinks — the next step rewrites every rejected position before reading
  it. <Anything the model must recompute after a rejection.>

## Speculative decoding (`engine/src/model/<drafter>.cc`)

- **Drafter**: <what it reads from the target (hidden rows, caches, selections), its layers, block size, how drafts
  are made (greedy / drawn)>.
- **Verify**: one target step over `[last, d_0 … d_k]` of every sequence (all logits); accept with `spec_accept`
  (`kernels/sample`) and the drafts' q (greedy drafts: one-hot; accept with p(d), else resample from p without d;
  P016 block verification for T > 0, the same distribution; greedy requests: argmax matching).
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history
  verifies the tokens that followed that text there in place of the drafter's; each verify row is drawn as plain
  decoding draws it, so the reply is the one it gets without copying; a wrong copy only costs rows.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `<family>` | <the model's own kernels> |
| `sample` | sampling (temperature, top-k / top-p / min-p, penalties, seeds), `spec_accept` (P016 block verification) |
| `linear` | bf16 / MXFP8 / NVFP4 linears (decode and prefill paths, P013 12-bit copy, P114 / P115 small grids) |
| `comm` | the dual-rail RDMA collectives (P001 all-reduce, P076 all-gather; CPU proxy, no SMs) |
| `misc` | small glue kernels, decode PDL (P380), paced L2 prefetch under the collectives (P350) |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant (`kernels/<family>/pNNN_<name>.cu(h)` or a branch in `model.cc`) and has an off switch:
`[patches] name = false` in `serve.local.toml`, or `G53_PATCHES="+name,-name"`. A patch that changes arithmetic must
give the base's bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py): a long prefill, prefill chunks,
decode, multi-row and mixed-slot steps, drafts and verify rows, copy rounds, checkpoint restores, all with the patch
off against on). Patches that change only the drafts or how many are verified keep the output distribution; their
drafts differ by design. A prefill kernel under the prefill rule passes the reference gate instead. Patches shared
with earlier engines keep their numbers; the model's own patches take new numbers.

## Communication (`engine/src/core/comm.*`, `engine/src/kernels/comm`)

- The link is found at every start (`server/settings.py probe`): the route to `cluster.worker_addr` gives the
  interface, the address, the RDMA device and its RoCE v2 GID; the other half of the same CX7 port is the second rail.
- P001 `rdma_ar`: every all-reduce (bf16 and fp32) as one-sided RDMA WRITEs over both rails with a CPU proxy, no SMs
  used; small calls in a low-latency path, large ones chunked through a pinned staging region (P079, P131 copy
  engines). P076 all-gathers on the same transport. NCCL is the fallback with the patch off — the same sums.
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260).

## Numerics against the reference

The reference is <stack> @ `<commit>` on <the weights as used>, written out in plain PyTorch
(`tools/ref/<model>_ref.py`; <why the official kernels do not run on GB10>). The rounding points follow it
([model.md](model.md)): <the rounding points>. Where the engine differs, on purpose:

- <each deliberate difference and why>;
- prefill kernels under the prefill rule sum in their own order.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) compares the engine with the reference layer by layer and
by final logits (KL, top-1, NLL) and requires the noise floor two lossless implementations show against each other.

## Phases

1. **Runs and answers correctly** — every kernel in its native format, one stream, plain collectives. One gate: the
   engine against the reference forward (`tools/ref/<model>_ref.py`, written from <stack>'s code) layer by layer,
   prefill, the cached decode path and a draft round ([engine/tests/gate.py](../engine/tests/gate.py)).
2. **Speed** — measured first ([engine/tests/step_prof.py](../engine/tests/step_prof.py)), then patches that keep
   the bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py)).
