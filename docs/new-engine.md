# Starting a new engine from `base`

Follows the common rules `../CLAUDE.md` §2 (steps 0–3) and §4. This page adds where `docs/ladder.md` and
`tools/floor.py` come in. One model, GB10 TP2, checkpoint precision, lossless only.

## 0. Copy
- `~/Projects/engine/<folder>`: copy `base` without `.git`, `git init`, author = GitHub noreply. No site data in the tree.
- `<folder>/CLAUDE.md` from `ENGINE-TEMPLATE.md`: date and name fields now; the model fields after step 1.
- Rename: image / container / env prefix (`<XX>_<section>_<key>`) in `start.sh`, `server/control.py`, `tools/*.sh`,
  `patches.def` macro prefix. Patch numbers start fresh; ids of patches carried from `base` keep their names.

## 1. Model research (read only)
- Checkpoint (config, model card, generation config, template / parser files, draft weights, license), the official
  serving code (the numeric reference: dtypes, rounding points, all-reduce dtype / order, routing, rotary, draft and
  accept rule), other implementations, other GB10 engines. Commit of every source; code under `ref/<name>/` (git ignored).
- Write `docs/model.md` first (one forward as formulas), then the "techniques to take" table
  (technique · source file:line · lossless? · expected gain (estimate) · taken).
- Mark what does not run on sm_121 (we write it) and what is approximate (left out, one line why).

## 2. Classify `base` parts
- Per the §2 table: as is / rename / adapt / new. Show the boss once, then go; a part that does not fit gets the
  recommended replacement in the plan, not a question each.
- New per model: tensor table (TP2 placement), loader, model forward + drafter, format kernels (GEMM, experts),
  model-block kernels (attention kinds, indexer, mixers), reference forward + gate.

## 3. Plan — one gate per stage
| stage | gate |
|---|---|
| tensor table + loader + reference forward (dumps per layer) | reference dumps reproducible |
| base kernels per family (all regime entries, base bodies) + model forward | correctness gate vs reference, layer by layer |
| server up (template, parser, effort, scheduler, KV pool, drafting) | server_check smoke / tools / thinking once |
| speed rounds per family and regime | `patch_check` bitwise per patch; `step_prof` ms |
| done | one server session: server_check, 1M needle, bench baseline (the boss runs the bench) |

### Where `docs/ladder.md` comes in
- At stage 2 (base kernels): each kernel family's brief pastes the ladder's day-1 checklist. The first version
  already has the step-kind flag, the four regime entries (decode ≤ 16, mid 17–128, prefill > 128, long context),
  PDL entry, K split with a fixed fold and per-stream workspaces reserved at load, same-input pair entry, prologue /
  epilogue slots, graph-capturable launches. Bodies may stay base; the hooks may not be missing.
- At stage 4 (speed): split agents per (family, regime) from the start, e.g. linear-decode, linear-mid,
  linear-prefill, experts-decode, experts-mid, experts-prefill, attention-decode/mid, attention-prefill/long,
  indexer, mixers, collectives, drafting. Each brief lists the ladder steps not yet done and the known dead ends.
  Mid (concurrency) is a first-round regime, not a late session.

### Where `tools/floor.py` comes in
- Stage 1 / plan: from the tensor table, the bytes and FLOPs a step reads / does per regime and rows (decode step,
  verify at B sequences, a prefill chunk at a context position) — the targets the plan writes down.
- Stage 4: every kernel / step measurement is set against its floor; within 20–25 % no patch unless the gain is
  large. Speed lists are ordered by (measured ms − floor), estimates and measurements kept apart.

## Rules carried over (short)
- Path by step kind, never by M alone; decode + mid keep batch-invariant bits, prefill may own its order (ref gate).
- Every patch: base stays, variant bitwise to base (prefill-rule kernels: reference gate), one line in `patches.def`
  with what changed and ms before → after; off patches keep their line as the record of a dead end.
- Measure only what decides; ms in rounds, tok/s once at the end.
