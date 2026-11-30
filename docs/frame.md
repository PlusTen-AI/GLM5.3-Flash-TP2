# Frame — what core gives, what a model writes

The model writes its weights, its layer math (kernel calls in order) and its drafter's forward. The execution
structure — step graphs, side streams, prefetch windows, prefill lanes, concurrent rows, the speculative round loop,
staged debugging — is `engine/src/core/` and is never rewritten per model. None of it changes a kernel, an operand or a
stream's launch order: a patch that moves work onto it stays bitwise equal to the eager base (patch_check).

## The model's Engine (model/model.{h,cc})
- `step(ids, pos, slot, seq_start, all_logits, rows)`: validates rows, builds the step's small host arrays, decides the
  scheduling, sends the inputs (`StepInputs`), then one of: `run_graph` (decode path, no taps), `forward_lanes`
  (one long prefill sequence), `forward` (eager). Updates histories and draft sources.
- `forward(M, B, R, max_pos, L0, L1)`: the layers L0 … L1 − 1 and (last part) the head. Every launch sized by the
  step's shape and switches only, so a captured graph replays it for any step of that shape. At a part's end every
  side stream is joined (`Sides::wait`, `L2Prefetch::join`).
- `run_graph`: builds the key (shape, switches, a hash of the active patches and env budgets), the part bounds
  (`parse_cuts`), and calls `GraphCache::run(key, nparts, cap, s, comm, eager, part)`.
- the drafter's forward, and a `SpecTarget` for the round loop (below).

## core/step.h
- `Sides` — `init(main, nevents)`; `fork(t)`: t waits for what main queued; `mark(t, k)`; `wait(k)`; `join(t, k)`;
  `cut(t)`: during capture only, an external event node at t's end before a join that a programmatic launch follows.
  The model picks which pieces of a layer run off the main chain (inputs ready, outputs read later).
- `L2Prefetch` — `init(&sides, stream, {window MiB…, delay µs, GB/s})`, `on` (this step), `configure(env string)`,
  `issue(ranges, n, window)` right before a collective (the model names the weights read next), `join()`.
- `GraphCache` — first call of a key eager, second captured in parts (comm `graph_seq` around each part), then
  replayed; LRU with the caller's cap; `made()`, `last_ms()`, `all_ms()` for the log line.
- `StepInputs` — `init({bytes…})`, `at(i)`; `send(ups)` eager, `send_pinned(ups, end)` for graph steps (two pinned
  buffers alternating; a replayed graph never reads host memory).
- `decode_path(M, dec_kind, small_rows, conc, conc_rows)` — decode-path scheduling for ≤ small_rows rows, or for a
  decode-kind step (verify, or one row a sequence) up to conc_rows; never in sync mode.
- `parse_cuts(s, n)`, `parse_list(s, v, n, sep)` — env strings.

## core/lanes.h
- `Lanes::plan(M, want, align)`, `n()`, `off(k)`, `rows(k)`, `half(k)`, `own(k, rank)`, `even()`.
- `ag_flat_async(comm, send, recv, bytes, s)` → ticket; `sp_gather(comm, lanes, k, rank, {(buffer, bytes a row)…}, s)`
  → ticket (sequence-parallel halves gathered in place). The model keeps its per-layer phase order; it joins each
  ticket (`comm.join`) only where the rows are read.

## core/spec.h
- `SpecSeq` (slot, pos, last, cap, sampling, penalties, seed, src_ok, drafts, conf), `SpecStats`.
- `SpecTarget` — the model's five callbacks: `reserve(slot, end)` (cache room, throws before any change), `verify(ids,
  pos, slot, ss, copy)` → logits [M][V] (the target step, every row kept as a draft source candidate), `commit(seqs,
  p0, n, keep)` (histories, rollback, draft sources), `draft(seqs)`, `emitted(tokens)` (optional).
- `Spec(slots, rows, ndraft, vocab, stream)` — `first(q, row)`, `round(target, seqs, draft_next, gate_on, gate)`,
  `copy(target, q, tokens, follow, draft_next)`, `stats`. Prob drafts: the drafter records `qd[slot]` and writes `qs`
  (`qs_alloc()`); the round verifies them with that q (standard speculative sampling) or one-hot q for greedy drafts.
  The gate stops at the first draft whose running Π σ(conf) falls below `gate` (a stopping time: exact).

## core/stage.h
- `chk_stage(s, what, __LINE__)` after each stage (a second source file adds a line offset, e.g. 4096),
  `chk_begin(s)`, `chk_layer(L)`; `set_sync_mode(m)` (1 sync + name the failing stage, 2 also wall ms by line),
  `prof_take()`; `sync_mode()` turns the side streams and graphs off.

## Writing a new model
1. Weights + layer math in `forward` on the main stream only (eager, M rows). Gate it against the reference.
2. Decode path: `decode_path` → side streams per sublayer (`Sides`), `GraphCache` with the step key, `StepInputs`.
3. Prefetch windows: list the next weights per collective, `L2Prefetch::issue`.
4. Prefill: `Lanes` + async collectives + `sp_gather` for replicated projections.
5. Drafter forward + `SpecTarget` → `Spec`. Every step is a patch with the eager base kept (patches.def), proven bitwise.
