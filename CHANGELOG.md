# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.5.28 — 2026-12-31
- `response_format` `json_object` / `json_schema` (GitHub #1, frankfurth): the answer is decoded under the schema's grammar (xgrammar, as vLLM's structured outputs) — with thinking from the token after `</think>` (the thinking stays free; also when the thinking budget closes it), thinking off from the first token; `/v1/completions` from the first token. A schema that does not compile, `json_schema` without a schema, or `response_format` with `tool_choice` `required` / a named function is a 400 (vLLM's / the later common's rules); `{"type": "text"}` and requests without the field unchanged. The rules of our later common layer, here as overrides of the pinned `server/app.py` and `server/grammar.py`; the binding gains `spec_mask` (core/spec's grammar masks, already in the engine); the vocabulary from the checkpoint's `tokenizer.json` (`chat_model.grammar_vocab`). Served when the image has xgrammar and the server runs draft rounds (the default) — otherwise the field stays a 400 as before
- image `glm53f-plus:b9a0e52b`: xgrammar 0.2.9 and transformers 5.17.0 added (`--no-deps`, the same line as the DeepSeek-V4.1 image; no base package changes) — `response_format` is served by the released image
- fix: the start's image check compares the nodes' images by their layer digests, not their IDs — a node whose Docker keeps images in containerd gives the same image another ID than an overlay2 node, so the head's image was sent to the worker again at every start (GitHub #1, reported by frankfurth)

## 1.5.27 — 2026-12-23
- tool calls: the argument tags (`<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`) count only as the model's own tokens, as `<tool_call>` / `</tool_call>` already did — a value holding them as plain text (a file about GLM's call format, a template, a parser) stays whole instead of ending at the first written `</arg_value>`; streaming and not
- tool calls cut by `max_tokens` or left open at the end token: the reply gives no calls (its closed calls too) and only the text before them, the finish staying (`length` when cut), as Meta's muse-inference does and as the DeepSeek-V4.1 and Mistral 5 Nano engines — before, the open call ran with its closed pairs (`{}` or a part of the arguments); calls are now given when the reply ends (a stream gets them at the end)
- malformed tool calls that vLLM's glm47 parser would run with an argument lost or empty (`<arg_value>` left out → `{}`, the last `</arg_value>` left out → that key gone, a stray argument tag between pairs) give no calls: the reply as written is the content, finish `stop` — before, the broken call ran
- everything else as vLLM's glm47 parser, the official one: a tool name the request did not offer is dropped (now with a warning that names it; the name glued to a key when `<arg_key>` is left out is such a name), a call written inside the thinking is a call; a history call's arguments that are not a JSON object render as `{}` as before
- `server/usecases.json`: 46 cases, 3 marked as vLLM reads them (a `<tool_call>` token in the answer or the thinking, a call drafted inside the thinking); the common cases (`usecases_std.json`) pass

## 1.5.26 — 2026-12-18
- common: the start check waits while a node's memory comes back after the image was sent to the worker (at most 300 s, only while it rises); outputs unchanged
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.25 — 2026-12-17
- common: OpenAI predicted outputs as a copy-draft source, measuring tools follow the served KV pool, EXL3 prefill / decode and vision attention options, the prefill fill_more and checkpoint-at-prefix hooks; outputs unchanged by default
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.24 — 2026-12-15
- serving: long prompts arriving together are read fewest rows left first, one that has waited while 4 chunks of the others' rows were read going first (`server.prefill_shortest` 4; before, they took turns, one chunk each); on an idle server a new prompt's first read waits until 40 ms after it came, so a burst shares one fill and one last-row step (`server.prefill_gather_idle_ms` 40; 12-13, 8 slots, a 60 ms window: first token at 4 at once 1.07 → 0.64 s, at 8 at once 1.29 → 0.85 s; a lone request on an idle server waits the 40 ms); while others decode, a prompt is read in 4,096-row pieces with one decode round after each (`server.decode_chunk` 4096, `server.decode_rounds` 1; 12-13, 4 staggered streams: the longest gap of a running reply 2.43 s with whole chunks). Only the order and the calls change: the same output
- serving: a reply that finds the KV pool full pauses until room frees, and when no running reply can go on the request placed last is preempted — its caches given back, read again from its prompt and reply so far, its stream going on with the same tokens (`server.pool_full = "preempt"`); only a reply running alone still ends with `length`
- fix: a prompt step that came while a request decoding alone ran copy rounds took the MTP's held row from the wrong kept row (one MTP cache position, and a read past its buffer); now from the saved kept rows. The target's tokens were not affected
- the block drafter's draft buffers sized for at most 12 drafts, within the 13 rows a verify step can take back (it makes 7)
- patches: the environment switch `G53_MLA_QP_FP8` becomes two patches, both off — 2035 `mla_dec_qp8` (FP8 Q / P in decode) and 2036 `mla_pf_qp16` (bf16 Q / P in prefill), numeric forms for tests and comparisons, not the default's bits; 230 `verify_cost` (off) retired with the server's verify-length estimate. 88 in `engine/src/model/patches.def`, 81 on by default
- P4004 `moe_dec_a16` stays on (the decode precision chosen in 1.5.18). Its cost is on record: a verify step of 4 sequences ran 10–14 % slower than with it off (two nodes, 8K prose, 3 / 5 / 8 rows 106.8 / 134.4 / 172.5 → 93.5 / 120.0 / 153.8 ms); one sequence the same
- code review: the GLM chat protocol (markers, efforts, the reasoning / tool-call parser) is the common `server/proto/glm47.py`, the indexer's score kernels the common `kernels/idxsel/score.cuh`, the MoE's decode tail and plan, prefill routing and plan and router the common `kernels/moe_common/glm.cuh` — one copy each with GLM-5.3, moved token for token (renders and 576 parser cases equal); dead mHC / MTP-indexer paths removed; the reference forward's `--experts-decode` defaults to `a16` (what is served) and the gate refuses a dump of the other form
- checked (two nodes, 12-15): the default patch set against the base implementation bit for bit, and every stage's hash equal to 1.5.23's golden
- the common layer from `common-1.6.19` to `common-1.6.20`: `/v1/completions` refuses empty prompts and token ids outside the vocabulary (400), honours `stop`, refuses the fields it does not implement; one media URL fetch for every model (`server/mediaurl.py`, `server.fetch_urls`, public addresses only); an idle session's history kept when a new conversation shares its start (P146); `./stop.sh` counts only this run's leftovers; `G53_PATCHES` between `serve.local.toml` and `--set`; the ring / pair transport's time limits; the drafts' NVFP4 copies decode subnormal e4m3 group scales exactly (none in this checkpoint's copies: the same drafts); the bindings' sampling glue in one header (no allocation per penalty call); the common kernels' duplicated epilogues written once (same bits), the bf16 linears' prefill tiles kept as in `common-1.6.19` (their shared form ran large prompt chunks slower: an 8,192-row chunk 1,441 → 1,478 ms on another engine; as before 1,440)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.23 — 2026-12-13
- common: prompt-end prefix checkpoints make room in a full pool (warm long prompts reuse len − 1 again); chunk-end checkpoints thinned; /metrics prefix_ckpt counters
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.22 — 2026-12-13
- decode: copy drafts in rounds of several requests too (`decode.copy_shared`, on; the binding's `spec_round_copy`): each request whose reply repeats text of its history verifies its copied tokens in the shared round in place of its drafts, the others their drafts — at most min(12, the logit rows / the round's requests − 1) copied tokens a request (8 slots: 12 at 4 requests, 7 at 8), each taken as a one-token greedy draft under the round's acceptance, so greedy replies keep plain decoding's tokens and sampled ones its distribution. A copying request's round is not counted as its drafter's (`Engine::copy_round`: the chooser of P3309 / P3310 skips it). Before, copies ran only while one request decoded
- measured (8 slots, served sampling, two nodes, the same 4 requests at once in both arms, seeds 1 … 4, 2,048 tokens a stream, copy_shared off → on in one load): a 1.6K-token file rewritten with one rename (thinking off) 223.0 → 271.7 tok/s together; prose on an 8K-token document (thinking on) 77.2 → 78.1. Greedy replies in mixed copy rounds have plain decoding's tokens; each request replayed alone gives the shared round's tokens
- fix: the first drafts of prompts whose last rows were read in one step are made one prompt at a time, as each gets alone (binding `spec_draft`); before, the MTP alone stopped there with an error. Reachable only with `server.prefill_gather_ms` above 0, which stays off here
- common: `Comm::rows_rdma` (row all-gathers over RDMA with the flat all-gathers left on NCCL) and `POp::whole_rows_at` (a whole-step op's row limit read as a plan is built) — not used by this engine; nothing changes here
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.21 — 2026-12-13
- decode: one drafter rule for every temperature — the drafter of a request decoding alone is chosen for every reply, greedy or sampled (P3309 `pick_every`, on; the temperature gate is gone and P3305 `draft_pick_sampled` is retired into it): per request and drafter, the expected tokens per table ms of its own rounds, a switch only when 5 % ahead; the block drafter is tried only after MTP rounds whose drafts were all accepted, and taken only right after such a try
- decode: rounds of several requests take one drafter for the whole round (P3310 `pick_shared`, on) — all MTP or all DFlash2, whichever gives the round the most expected tokens per table ms (a switch only when 5 % ahead); the MTP's requests in one chain of 2 … 5 drafts, DFlash2's in one batched forward, each request's drafts cut by its drafter's own stopping rule (the thresholds of a round of one). Before, such rounds drafted a fixed 2 with the MTP. Any choice is exact: the target verifies every draft (greedy tokens identical, sampled the same distribution)
- measured (8 slots, served, two nodes, P3309 + P3310 off → on in one load with the cells interleaved): a coding request (temperature 0, effort low, 256 tokens, total tok/s) 1 / 4 / 8 at once 48.7 / 95.0 / 136.7 → 52.9 / 97.7 / 142.2, the replies' tokens identical (39 / 39 streams); `server/bench_lite.py` (8K-token context, 2,048 tokens a stream, served sampling) coding 1 / 4 at once 46.4 / 88.5 → 51.9 / 90.8, prose 38.7 / 76.9 → 39.7 / 77.9
- memory: the block drafter's context rows of a slot's MTP rounds are kept aside in every round (256 rows, 10 MiB a slot): +60 MiB a node at 8 slots
- patches: 87 in `engine/src/model/patches.def`, 81 on by default
- common: the server sends the reasoning text under both keys again, `reasoning` and `reasoning_content` (the same text; 1.5.20 sent `reasoning` only); prompts arriving together read together (`server.prefill_gather_ms`, 0 = off, off here); the FP8 GEMM library's one-group raster and copies after the operand reads (GemmModel `e8_rast` / `e8_ilv`) — off unless an engine turns them on
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.20 — 2026-12-13
- prompts read together (`server.prefill_pack`, on): the fills of waiting prompts in one step of several sequences and their last rows in one step, which runs each sequence's rows on the kernels it gets alone (prefill above 16 rows, decode up to 16) and gives back the logit rows in order — each prompt's first-token logits, token, drafts and caches bitwise as alone. Measured (8 slots, a coding request, temperature 0, 256 tokens, total tok/s): 4 at once 84.6 → 94.9, 8 at once 112.2 → 140.7; first token at 8 at once 2.40 → 1.31 s (median; slowest 4.67 → 1.32 s)
- prefill, bitwise: a prompt fill no longer runs the lm_head and the logits gather over its last row, which nothing reads (P4006 `fill_nologits`, on) — about 1.2 ms off every prompt fill (median of 6 pairs); the last row's logits, the first token and the drafts unchanged
- `server.checkpoint_inside` stays off here and the engine has no `fill_ckpt`: saving the checkpoint inside the step was tried and gave a cold 8K / 32K prompt the same first-token time as ending the step at it
- patches: 86 in `engine/src/model/patches.def`, 79 on by default
- common: the server sends the reasoning text under one key, `reasoning`, as vLLM does (`reasoning_content` is no longer sent beside it; an incoming assistant message may still carry either name); prompts read together (`server.prefill_pack`), a checkpoint saved inside a prefill step (`server.checkpoint_inside`, `fill_ckpt`), copy drafts in shared rounds (`decode.copy_shared`, `spec_round_copy`), P133 `ar_fused2`, the FP8 GEMM tile's epilogue operands staged in shared memory (GemmModel `e8_mulq` / `e8_eadd`) — all off unless an engine turns them on
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.19 — 2026-12-12
- chat: a message whose content is a list of text parts reaches the chat template as a list, as vLLM hands it to this template (content format "openai"), and the template joins the parts with nothing between — before, the server joined them with "\n" first; an assistant message's parts are joined the same way before its reasoning is split off (`server/chat_model.py`). Plain string messages render exactly as before
- common: a chat template's content format ("openai" / "string") is detected from the template as vLLM does (`server/proto/render.py`); a model may name it (`chat_model.CONTENT_FORMAT`)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.18 — 2026-12-12
- decode: the decoder's routed experts run W4A16 for every row that is not a prompt row (decode, verify, forced tokens) — bf16 activations on the same stored 4-bit experts, the per-expert weight scale, no activation scale — as NVIDIA's serving recipe for this checkpoint does (`VLLM_B12X_MOE_FP4_FORCE_A16`, `B12X_W4A16_A4_PREFILL`); prompt chunks stay W4A4 bit for bit (patch 4004 `moe_dec_a16`, on). Higher activation precision than the label's A4 at the same speed: the MoE call 1 / 6 / 12 / 24 rows 0.314 / 1.396 / 2.584 / 4.373 → 0.311 / 1.394 / 2.581 / 4.362 ms; reference gate (decode rows W4A16) greedy tokens 9 / 9
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.17 — 2026-12-12
- common: a model can own ./start.sh download when its nodes hold one rank part each (hook download_rank); GEMM library format MXFP4 weights with FP8 activations (kGemmMx4A8) and the expert format file for it — other engines' kernels and output unchanged
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.16 — 2026-12-12
- README: how prompts are read — prompts that arrive together take turns, one chunk each, so their first tokens come close together (the sentence said one at a time)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag)

## 1.5.15 — 2026-12-12
- README: the 1.2.0 tables measured again on 1.5.14 with the same `server/bench_lite.py` method (two nodes, served defaults, sampled) — a 128K-token context: one stream 47.2 tok/s, four together 85.6, cold 128K prompts 3,414 tok/s (first token 38.4 s) and 3,398 with four at once; decode by item at 8K, one / four streams: JSON 52.4 / 96.2, reasoning 53.1 / 91.6, summary 54.6 / 92.8, prose (Korean) 41.9 / 83.2, counting 67.6 / 135.6; the tables' columns grouped by version. Documents only: the engine is 1.5.14's
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag)

## 1.5.14 — 2026-12-12
- decode at temperature 0, a request decoding alone: its drafts a round by the stopping rule sampled requests already had (1 … 5 drafts from the drafter's own probability of each draft) instead of a fixed 2 — patch 809 `spec_greedy`, on; the reply's tokens are identical, only the rows a round verifies change
- decode at temperature 0, a request decoding alone: the DFlash2 block drafter (`incoai/GLM-5.3-Flash-DFlash2` @ `6cc6c48`, fetched by `./start.sh download`, 2.2 GiB; its layers run from 4-bit NVFP4 copies) is loaded beside the MTP and drafts the rounds a chooser gives it — 7 drafts from one forward, verified as far as the stopping rule keeps them; the chooser picks round by round from the request's own rounds (patches 3300 `dflash_w4`, 3301 `dflash2`, 3302 `draft_pick`, 3303 `dflash_rule` on; 3305 `draft_pick_sampled` off). Sampled requests and several requests at once draft with the MTP exactly as before; a node without the drafter's files starts with the MTP alone
- measured (engine level, not bench_lite: one stream, temperature 0, effort low, three short prompts × 3 replies to their end, two nodes): code 51.2 → 63.2 tok/s, prose 37.5 → 37.8, a JSON list of squares 53.9 → 90.5; the 9 replies have the same tokens
- `server/bench_lite.py` on the served defaults (sampled, 8K-token context, 2,048 tokens a stream, two nodes): code 50.0 tok/s one stream, 86.9 four streams together; prose 40.3 / 78.1; a cold 8,058-token prompt's first token 2.84 s, its next turn (+6,474 tokens) 2.96 s
- fix: one request's verify rows are at most 13 (`decode.copy_rows` 16 → 13; a setting above 13 is refused at the start). A 16-row copy round that kept only its first rows could leave a wrong pooled indexer key behind, which changed later tokens once the context passed 2,048 tokens
- decode: the MoE's routing is launched before the shared expert (patch 2609 `moe_route_first`, on; bitwise): a verify step −0.5 … −0.8 ms at 1 … 8 rows of one stream, −0.6 ms at four streams of 3 rows
- API: `/v1/completions` prompt log-probabilities in vLLM's two forms, not streamed — `echo` + `logprobs: N` (the prompt's tokens and the reply's first token; `max_tokens` must be 1) and `prompt_logprobs: N` (N ≤ 20), from the model's own head over the prompt's rows (a 28,900-token document: mean NLL 0.6967 a token); `ignore_eos`; `cache_salt`
- memory: the block drafter takes 2.0–2.5 GiB a node (measured after loading); the served KV pool at `memory_free_gib` 10 is 10.1 GiB a node, ~3.2M tokens (12.2 GiB, ~3.8M before)
- common: the stopping rule for greedy sequences (patch 809 `spec_greedy`, default off); the optional engine call for prompt log-probabilities with `/v1/completions` `echo` + `logprobs` / `prompt_logprobs` (engines without the call keep the 400), `ignore_eos`, `cache_salt`
- patches: 83 in `engine/src/model/patches.def`, 77 on by default
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.13 — 2026-12-12
- memory: no kernel of the default build uses a bulk async copy any more — patches 2417 `mhc_fn_cpa` (the mHC schedules), 2122 `idx_hist_cpa` (the indexer's long-context decode pass) and 2034 `lat_pf_cpa` (the bf16 prompt attention), all on and bitwise the base kernels; on sm_121 the first launch of a bulk-copy kernel raised CUDA's per-thread stack (1.0 GiB a node), which now stays free
- settings: `server.memory_free_gib` 12 → 10 (`serve.model.toml`): the KV pool takes 2 GiB more on each node
- speed, patches on against off in one run (two nodes, decode with thinking on at 8K and 128K context, one and four sequences): no difference outside the cells' own scatter (four sequences, round time +1.4 / −1.2 / +1.0 / −0.3 %); a 13-chunk prompt 30.3 s against 30.4 s
- common: the mHC library's schedules without bulk copies (patch 2417, default off)
- patches: 77 in `engine/src/model/patches.def`, 71 on by default
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.12 — 2026-12-12
- common: latent prompt kernel form without bulk async copies (patch 2034, default off); server_check's loop line judged by the loop guard's own rule; conc_prof --replies
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.11 — 2026-12-11
- common: ring collectives (second channel, nap form of large calls), block-drafter library additions, wavefront lanes, op and collective trace points with timeline tools, build-lock takeover — all default off
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.10 — 2026-12-10
- common: prompt chunks: row exchange for the MoE output, 8-bit operand rows from the producer (off unless an engine turns them on)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.9 — 2026-12-09
- common: 8-bit prompt chunks setting (server.prefill_8bit int8 | fp8, server.prefill_attn_fp8; off unless an engine turns them on); /v1/completions streams the usage chunk; README number tables as markdown
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.8 — 2026-12-07
- common: log lines: only the [tag] is colored; OK text is plain (warnings yellow and failures red as before)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.7 — 2026-12-07
- common: the engine build's compiler lines go to the build log only (the screen shows the build start and end; a failed build shows its first errors)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.6 — 2026-12-07
- common: tool-call grammar for tool_choice auto calls and drafts kept inside constrained calls (P808, off unless an engine turns it on); the ring proxy naps after 50 ms idle (no idle CPU spin)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.5 — 2026-12-07
- common: memory guard (bounded wait, then 503 + Retry-After), ring caches from the KV pool (ring_kind), the tool-call grammar hook (P808, off), sampled draft rounds verify with the drafter's own truncation, the DSpark library; defaults unchanged (goldens identical)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.4 — 2026-12-06
- common: ./start.sh download: a model hook for extra files (Qwen: the loop adapter when it is on)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.3 — 2026-12-06
- common: step_prof: stage lines in fixed regions (a model's own lines no longer run past the table); Qwen: the loop adapter option
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.2 — 2026-12-06
- common: the latest common layer — engines are no longer pinned to a common version; outputs at the defaults unchanged
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.1 — 2026-12-04
- prefill after the first answer: P708 `rdma_replay_seq` (new, on) — the CUDA-graph cache counts the RDMA transport's calls each captured graph holds and adds them at every replay, so the host keeps the transport's call count and the copy-engine path of large all-reduces (P131 `rdma_ce`) stays on after the first decode graph is captured; before, a server's prefill fell back to the SM-kernel all-reduces for the rest of the process once its first answer had decoded. The same bytes and the same sums; measured (TP2, an 8192-row chunk after a capture, at position 0 / 8192): 2349.4 / 2404.4 → 2294.4 / 2321.5 ms, the time before any capture
- the common layer from `common-1.5.0` to `common-1.5.1` (P708 only): the same output — with P708 on, off and before any capture, a prompt chunk's logits after a decode graph are bitwise identical
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.5.0 — 2026-12-04
- vision: the tower's attention (bidirectional within each image and each video temporal group, 16 heads × 64) runs on the common layer's vision library (`engine/src/kernels/vision/vit.{h,cu}`, `vit::attn` with this tower's row layout as its shape) — this engine's kernel moved there with its shape constants as arguments, the same loads, MMAs and float operations in the same order; the copy in `kernels/vision/vision.cu` is gone. The same bits: the tower's output and every intermediate it taps, for an image and a two-group video in one call, bitwise 1.4.0's
- server: a request's decoded images and clips (the patch bytes the tower reads, host memory that GB10 shares with the GPU) are let go once the prefill has fed all their rows — a video's after its last temporal group — instead of when the request ends; prefix reuse is unchanged (it compares the media by digest). New setting `server.max_media_tokens`: a request's image / video tokens at most, a 400 above it; 0, the default here, = no cap beyond the 64 images and 2 videos a request
- memory: NCCL's 2 channels (1.4.0) now need P076 `rdma_gather` on as well as P001 `rdma_ar` — both on by default here, so unchanged; with P076 off NCCL keeps its default channels (its all-gathers' speed)
- the common layer from `common-1.4.1` to `common-1.5.0` (the vision library, the media release and cap, the NCCL rule above): the same output — patch_check's golden stages bitwise (14 of 14); a server check passed (smoke, images and video)
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.0 — 2026-12-03
- memory: NCCL sets up 2 channels instead of its default (up to 64) while P001 `rdma_ar` is on (the default): the all-reduces and the row gathers go over RDMA, and NCCL carries only the start's small gathers and an odd-sized all-gather. About 1.5 GiB a rank less pinned host, device and heap memory (measured with NCCL 2.30 on another engine of the same common layer), which the KV pool takes; the same sums and bytes. A `NCCL_MAX_NCHANNELS` already set wins
- fix (server): a streamed reply's first chunk (the role chunk) goes out with the first generated token, as vLLM's, not before the prefill — a client that timed the first chunk read a time to first token of about 0 s; `bench_lite.py` read: a reply whose first token the parser hides gets its first token at its end (the bench's rule); `checks/server_check.py`: the model hook ANSWER_FRAME (default 0, as here)
- fix (build): the engine's build at the start follows every file a compile reads (`patches.def` and other included files, not only `.h` / `.cuh`), so an update that changed only such a file no longer reuses the old objects
- the common layer from `common-1.3.1` to `common-1.4.1`: the kernel library paths this engine runs keep their bits (the libraries checked against `common-1.3.1` without weights — linear, GEMM, index selection, EXL3: 453 cases, at the defaults and with every patch off). New there and not used here: an INT8 g32 linear copy, the EXL3 mcg codebook and K 2 tiles, `weights_done` and the load-memory line (`LoadMem`), the scheduler's hooks for a reply that opens its own blocks (off unless the model's chat sets them)
- development tools: `engine/tests/lib_check.py` (the kernel libraries against a pinned common revision, bit for bit, no weights) and `test_lin_int8.py`; `mem_report.py` fills its slot before the position chunk; the tests' prompts default to the first of `/work/results/ref`, `/work/ref` that exists; `tools/watch.sh` calls a run clean only when both ranks' containers exited 0; timed runs (`agent.sh --gpu`, `tp2.sh`) keep builds off the node
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.3.1 — 2026-12-03
- the KV pool, the start's room check and the memory watch (the admission floor, `/health`, `/metrics`) go by MemAvailable, not MemFree: GB10's driver takes page cache back for CUDA memory (measured: 82.7 GiB allocated with 29.6 GiB free and 89.5 GiB cached), so page cache left by builds or other readers no longer shrinks the pool or stops a start; `/health` names the node memory `available_gib`
- measured: the KV pool 10.5 GiB after a start with an empty page cache (8.5–10.2 GiB by MemFree); an answer right

## 1.3.0 — 2026-12-03
- `cluster.weights_on` (new; default `both` = as before): `head` / `worker` keeps the checkpoint's weight files on that node only — the other node reads its half from it over the CX7 link while the engine loads (TCP on the CX7 address, `cluster.weights_port` 29651) and keeps only the small files (config, tokenizer, template). The same bytes land in memory (rank 1's 87.5 GiB compared byte for byte with its own copy); serving is the same. The node with the files keeps what it read in the page cache while the next 16 GiB are read (both ranks load layer by layer and much of what one reads the other reads too), so its disk is read about once and the start takes about as long as with a copy on each node. After loading the reader closes its connections and the node with the files drops their pages; nothing stays busy (idle CPU 0.5 % / 0.3 %)
- measured (GLM, files on the worker): loading 36 → 36 s on the node that reads over the link and 35 → 37 s on the one with the files; the KV pool 9.7 GiB, within what the same start gives from run to run (8.5–10.2 GiB)
- `./start.sh download` fetches onto the node with the files and copies the small files to the other; `check` and the tensor table (made on the node with the files) follow the setting
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag)

## 1.2.2 — 2026-12-02
- fix: `/health` answered 500 right after the start (the memory guard's per-node free memory was NaN until its first reading, which JSON cannot carry); those values are now `null` until measured

## 1.2.1 — 2026-12-02
- fix (start / stop): a rank stopped in the middle of its engine build left the build's lock file (`.work/cache/ext/<module>/lock`), and the next start's build on that node waited for it forever (the ranks then waited for each other at the bootstrap); `./start.sh start` and `./stop.sh` now remove such a lock once the server's container is gone, with one `[build]` line

## 1.2.0 — 2026-12-02
- the common layer under it, the same bits: the MoE W4A4 / W4A16 format code (NVFP4 policies, the pair chain, P1200's scale layout) in the common expert library (`engine/src/kernels/expert/`), the same instructions as 1.1.0's kernels; the weights loader's rules as functions (two new rules for other engines); four prefill GEMM kernels of the library changed only in instruction order
- P900 `tune` (new, on): kernel choices by shape from the model's measured table (`engine/src/model/tune_table.h`, written by `tools/tune.py`: only candidates bitwise equal to the rule's choice, a row only where one measured > 3 % faster twice; other shapes and P900 off keep the rule) — 20 rows here: MXFP8 / FP8-block prefill tiles at 129–512 rows (kda.qkv 512 rows 494.6 → 366.8 µs), decode token tiles at 9–96 rows (dsa.q_b 48 rows 70.8 → 62.5 µs), two linears' prefill tiles (mtp.eh 8192 rows 3947 → 3479 µs)
- P773 `lin_pdl_async` (new, off here): another decode-linear PDL order of the common layer; 72 patches, 67 on
- fix (common communication): an all-gather over NCCL or the ring (P076 `rdma_gather` off, or more than two nodes) grew its scratch by free + malloc while a captured CUDA graph still held the old buffer, so replaying that graph wrote freed memory; a grown scratch is now a new buffer and the old one stays until close. The default path (P076 on, two nodes) uses no scratch: unchanged
- the same output: patch_check's golden stages are bitwise 1.1.0's (14 of 14); the same speed (prefill 8192 rows 2233.7 → 2222.0 ms, a drafting round c=1 70.79 → 70.60 ms, c=4 107.26 → 107.41 ms); a server check passed (smoke, tools, thinking and its budgets)
- tools: patch_screen also measures verify steps at 128K (W4), 8192-row chunks at 128K (W5) and drafting rounds of 1 / 4 sequences (W6); `tools/tp2.sh` removes a stopped build's or run's containers on both nodes — on GLM all 58 patches screened, no default changed; step_prof's group profile (`--steps`, `--verify`, `--prefill-at`, `--nsys`) — GLM's usage unchanged
- image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.0 — 2026-12-02
- kernels moved into the common layer's library (`engine/src/kernels/`: gemm, moe_common, latent, idxsel, mhc, delta): one skeleton per family with this engine's policies (accumulation order, rounding, split rules) as constants — the same kernels and the same bits; each family was compared bit for bit with the old kernel on random inputs and timed (no slowdown)
- the same output: patch_check's golden stages are bitwise 1.0.0's (14 of 14)
- patch numbers follow one list across the engines of this family (common 1–999, formats 1000s, blocks 2000s, drafters 3000s, model-only 4000s); every patch keeps its name — `G53_PATCHES` and settings are unchanged — and `patches.def` notes the old number (`was P…`); `idx_pf_sel` is now `idx_pf_hist` (the old name is still accepted)
- removed patches that stayed off because they measured no gain or a loss, or never ran because another patch takes every case first: `rdma_numa`, `ar_graph_seq`, `moe_dec_route`, `gemm_pf_mx`, `kda_pf_ws2` — `G53_PATCHES` naming one of them is an unknown-patch error
- tools: `engine/tests/patch_screen.py` measures every runtime patch once against the defaults in one load (A/B/A, a re-measure for any change beyond the noise, the output compared bit for bit) and reports it — it writes no defaults

## 1.0.0 — 2026-12-02
- the engine and server on a common layer shared, file for file, with the other GB10 engines of this family: a fixed engine interface (iface 1, docs/iface.md — `init(cfg)` returns the engine's facts, which the server checks; every fill / step / run names its kind, PROMPT / LAST / INJECT / DECODE / VERIFY, and the binding's table picks the kernels), the common server (main, scheduler, KV guard, HTTP front, chat front, settings, control) and the model's part in `server/model.py`, `server/chat_model.py` (GLM's reasoning / tool-call parser, before in `server/chat.py`) and `serve.model.toml`
- the same output: patch_check's golden stages are bitwise 0.1.5's (14 of 14: a long prefill, prefill chunks, decode, 5- and 16-row steps, MTP drafts and their logits, sampled tokens, copy rounds, a checkpoint restore), and a server session passed (smoke, tools, thinking, the same tokens alone / at once / again for sampled and greedy requests, prefix reuse ≥ 99.8 %, `/metrics` the same 38 names)
- settings: `serve.toml` holds the common settings, `serve.model.toml` GLM's defaults over them (the keys and values of 0.1.5's `serve.toml`: a 0.1.5 `serve.local.toml` works unchanged); new `[cluster]` keys `world` (2), `nodes`, `node_addrs`, `proxy_cpu`
- names unchanged: `G53_*` variables, containers `glm53f-tp2-plus`, image `glm53f-plus:24f6df8e` (the same Dockerfile, so the same tag; the engine is compiled again at the first start), `owned_by` `glm53f-engine`, the `/metrics` names; `plus.toml` (new) holds them and `tools/rename.sh` is gone
- the common layer runs more than two nodes as a ring (one RDMA ring transport for every collective, `cluster.world` > 2, `tools/tpn.sh`); GLM's engine is built for two (`server/model.py` WORLDS = (2,)), `./start.sh check` says so for another world, and the two-node path is unchanged
- server: a prefix restore takes the longest checkpoint below the common prefix, not at it — the MTP's row at a checkpoint holds the token after it, which at the common prefix is the old history's: the drafts after a restore are now a cold read's (the output's distribution was the same either way)
- tools: `server/test_sched.py` runs the scheduler against a fake engine (no GPU); docs/frame.md, ladder.md and new-engine.md are the common layer's; patches.def lists the common linear's P193 lin_small64 (off here)
- the common layer as it stands after Qwen's move onto it: `/metrics` adds `glm53f_copy_rows_total` and `glm53f_copy_tokens_total` (copy rounds' verify rows and emitted tokens; the 38 names above stay), and the development preflight (`tools/preflight.sh`) counts the checkpoint's shards by `server/model.py` WEIGHT_GLOBS as `./start.sh check` does (GLM's `tensors/` too: a larger count, the same verdict); the rest are optional model hooks GLM does not use (another meminfo field, the model's own /metrics lines, a media placement hook, an `[alias]` to a patch)

## 0.1.5 — 2026-12-02
- server: a long session continued alone no longer waits forever when its own prefix checkpoints fill the KV pool — they give their chunks back after everything else (least recently used first, its newest last), and when nothing runs and the request does not fit beside the checkpoint it would restore, the slot starts over
- server: a checkpoint restore or takeover that finds no chunks for its copies is admitted again as a start over (it went on with the restore's smaller reservation and could meet "KV pool full" while reading); the engine's restore counts what it gives back (the chunks past the checkpoint, the slot's later checkpoints) before it decides there is no room
- server: a planned checkpoint point that falls on a prefill chunk's end is taken (it was skipped)
- server: /v1/completions and /detokenize parse and decode off the event loop (a bad JSON body to /v1/completions is a 400)
- engine: the KV pool is the same size on both ranks — the start pool chosen by the node with less free memory, kv_pool_init from each rank's MemFree + its pool (two different start pools gave two final ones: one rank's "KV pool full" while the other went on); the pool and the memory watch read MemFree, as `server.memory_free_gib` says (GB10's CUDA allocates from free pages, not the page cache)
- engine: the drafter's buffers are zeroed before first use (the zeroing ran on the legacy stream, unordered with the first sampled round writing its q rows)
- engine: a takeover (ckpt_share) leaves the MTP drafter at the checkpoint's position (each one logged an "[mtp] … (gap)" warning)
- tools: test modules are rebuilt by their inputs' content (inputs.json beside each; rsync keeps the Mac's times, so an edit older than the last build was skipped); rank 0 stops after G53_BOOT_TIMEOUT_S (900 s) when rank 1 never connects, and after 300 s at the RDMA bootstrap, instead of waiting forever

## 0.1.4 — 2026-12-02
- server: prefix checkpoints in one pool all slots share (128, least recently used out; never a slot's newest), kept also at the start of a prompt's last message and 1,024 tokens before its end — the same document with another question, or an edited last message, reads ~1K tokens again instead of up to 8K; a free slot takes over a busy slot's checkpoint with the caches below it mapped again (no copy, no second read)
- server: /metrics' num_drafts counts the drafts each sequence verified from the engine's own count (spec_verified), not a Python copy of its rule

## 0.1.3 — 2026-12-01
- server: `server.plain_specials` takes effect (the chat front was built without it; the default, true, was unaffected); a prompt's template render and tokenization (chat, /tokenize, /v1/completions) run in a prep thread, off the event loop, so the other requests' streams go on meanwhile

## 0.1.2 — 2026-12-01
- server: `server.kv_pool_gib` caps the KV pool again (it went to the binding's unused third argument; the default 0, no cap, was unaffected)

## 0.1.1 — 2026-11-30
- weights: `./start.sh download ablit` — Piecrust's abliterated FP4-Local (@5c15d09): the 2 edited files fetched, the 40 stock ones hardlinked after a sha256 check (variants may name their own repository)

## 0.1.0 — 2026-11-30
- engine: GLM-5.3-Flash (NVIDIA FP4-Local: NVFP4 / MXFP8 / FP8 blocks, `zai-org/GLM-5.3-Flash`) on two GB10, TP2 — 34 KDA layers split by heads (fp32 state), 11 sparse-MLA (DSA) layers whose FP8 latent rows and pooled indexer keys are split by position (256-token pages) with an exact two-rank top-512 merge, mHC 4 streams, MoE 288 top-8 + shared split by intermediate, dense MLP 0–2, the vision tower on rank 0, MTP drafts (the checkpoint's layer 45); the step is one op table a layer kind (core/program), whose derived schedules (side streams, L2 prefetch, graph parts, prefill lanes + SP) are bitwise its eager order
- formats as labelled, native MMA: routed experts NVFP4 W4A4 (`kind::mxf4nvf4`, one activation scale a layer and input as vLLM on GB10), MTP experts NVFP4 W4A16, KDA / dense / lm_head MXFP8 W8A8 (`kind::mxf8f6f4` block-scaled), DSA projections and shared experts FP8 128×128 blocks W8A8 (per-token 128-group activations); the attention cache FP8 in Z.ai's Blackwell serving format (`fp8_ds_mla`: 512 e4m3 + 4 fp32 scales a row), 3,366 B a token a rank with the position split (bf16 rows replicated would take 12,684); the routed experts' csf_32x2_v1 scales kept compressed for the kernels P611 (−3.7 GiB a rank)
- correctness gate: the engine vs the Python reference forward (vLLM @1b9e16f numerics, the checkpoint's formats as labelled, TP2 rounding emulated) within the noise floor of two lossless implementations — greedy tokens 9/9, prompt rows top-1 0.891 and KL 6.98e-2 against the engine's own decode-vs-prefill noise of 1.46e-1, decode KL ≤ 2.5e-2; the MTP's 5 drafts = the reference's; the vision tower vs the reference 10.6 % relative (the reference's own fp32 vs fp64: 10.3 %, the W8A8 tower's rounding), and in TP2 the image rows' input embeddings equal the tower's output bitwise
- decode / verify, bitwise (patch_check): verify @8K 1 / 6 rows 36.6 / 73.5 → 36.73 / 68.37 ms (3 rows 52.41; in the merged tree, each patch's own A / B below) — grouped small projections in one launch P671 (1 row 37.58 → 36.65), side chains P672, the absorbed query riding the indexer's gather P674 (125 → 114 collectives a step), mHC early launch P675, norm PDL P676, 12-bit copies of the small bf16 projections P679 (1 / 3 rows 37.19 / 54.60 → 36.67 / 54.10); compressed expert scales P611 (a MoE layer M 6 / 24 / 64 1.394 / 4.487 / 7.229 → 1.350 / 4.337 / 7.030 ms); sparse attention P633 (M 1 @128K 0.039 → 0.037 ms, M 64 0.335 → 0.312); indexer selection P640 / P641 (@1M 1 / 64 rows 0.212 / 1.052 → 0.188 / 0.854 ms) and P645 (0.189 / 0.825 → 0.175 / 0.669); the shared expert's SwiGLU quantization in its GEMM P623 (M 6 0.0457 → 0.0430 ms)
- prefill, bitwise: MXFP8 GEMM tiles P620 (M 4096 kda.q+k+v 3.72 → 3.63 ms) and P624 (kda.q+k+v 3.586 → 2.917, lm_head 21.86 → 17.86), FP8-block tiles P621 (dsa.o 3.167 → 2.760), MoE 128-row tiles / fused router / grouped down inputs P610 P613 P614 (a layer at 8192 rows 19.62 → 18.31 ms, then 18.24 → 17.95), KDA core warp-specialized P660–P662 (T 4096 2,390 → 971 µs), sparse attention P630 (4096 rows @128K 13.91 → 12.83 ms), indexer P642 / P646 (4096 rows @128K 5.99 → 5.31 ms, @1M 32.70 → 31.67), mHC boundary P651 P652 (M 4096 1,968 → 1,821 µs), grouped small projections P670 (@128K 2,795 → 2,656 ms a chunk), the MoE all-reduce as a lane-wise reduce-scatter P673 (@128K 2,761 → 2,649) — 8192-row chunk @0 2,754 → 2,246 ms, @128K 2,841 → 2,324 (with the own-order kernels below)
- prefill, own order: the FP8 Q / P attention of FlashInfer's sparse_mla_sm120 (Z.ai's Blackwell path) for prompt chunks, with P634 P635 (4096 rows @128K 12.83 ms with bf16 Q / P → 9.31), gate 9/9 at KL 6.98e-2; the attention partials merged after W_UV (V space: 32 → 16 KiB a row exchanged, ~191 → 95–98 ms a chunk; 4.46e-3 from fp32 vs decode's order 3.19e-3 — the gate's 64-token prompt does not reach it) — 8192-row chunk @0 2,472 → 2,379 ms, @128K 2,546.5 → 2,461.1
- drafting: the checkpoint's MTP (chained drafts reusing step 0's token list, on the split cache), drafts drawn with the request's sampling and verified with their q rows; an NVFP4 copy of the lm_head for the draft logits P601 (the same acceptance, a 5-draft round 12.25 → 8.66 ms); drafting PDL, L2 prefetch, q rows on a side stream and a two-part graph P680–P683 (5 drafts B 1 / B 4 12.67 / 16.91 → 12.58 / 16.37 ms, rank-0 half); the drafts of a round by a stopping rule P684 (a one-sequence round drafts j + 1 only while Π q_i(d_i) ≥ 0.56 / 0.61 / 0.58 / 0.59, up to 5; rounds of ≥ 2 sequences, greedy ones and the first after a prompt draft 2 — the decision never reads the draft it decides on: greedy tokens identical, sampled the same distribution)
- measured, not taken: decode side streams P600 (verify 1 / 6 rows 36.22 / 68.27 → 36.62 / 69.44 ms: off), one-row MoE routing items P612 (plan M 1 25.8 → 34.2 µs: off), a one-launch mHC decode (slower at every M: dropped), a reduced-vocabulary draft head (within noise of the full one), the DFlash2 drafter (incoai/GLM-5.3-Flash-DFlash2 @6cc6c48, built and checked — 48 greedy tokens = plain decoding — then off: a round at 1 / 4 sequences with MTP 2 drafts 55.0 / 108.1 ms for 2.28 / 2.46 tokens a sequence, DFlash2 3 drafts 63.9 / 126.2 ms for 2.54 / 2.72, 7 drafts 86.8 / 175.8 ms for 2.85 / 3.19: every extra verify row costs ~5.6 ms of experts), its NVFP4 layer copies P710 (round 6.11 → 4.13 ms; off with it)
- server: the checkpoint's chat template unchanged; vLLM's glm47 reasoning and tool parsing on token ids; effort none / enable_thinking false close the thinking with the template's empty think block (the template has no off switch); images and video (`image_url` / `video_url`) by smg's llm-multimodal rules, video decoded on NVDEC, fetched and prepared off the event loop; copy rounds within the KDA layers' 16-row verify records (`copy_rows` 16); /metrics speculative counters per draft position
- prefill, bitwise: FP8-block GEMMs in P624's main-loop form P627 (M 4096 dsa.o 2.658 → 2.184 ms, q_a+kv_a 0.713 → 0.551, sh.down 0.373 → 0.297), dsa.o's quantized input written by the attention merge P628 (merge 0.826 → 0.671 ms, one quant launch less) — 8192-row chunk @0 2,246.4 → 2,217.5 ms (3,694 tok/s), @128K 2,324.2 → 2,292.9 (3,573)
- server: prefix checkpoints saved over the dropped one's chunks (no unmap / map a chunk once a slot has 8: a cold 995K prompt 380 → 329 s), the newest never dropped, one taken before a prompt's last row (the same prompt again: first token 2.0 → 0.05 s for 6K tokens); a request waiting for room retried within 50 ms; a request's draft random draws independent of what its slot ran before (a seed gives the same text from a reused prefix)
- serving (./start.sh): server_check 55/55 (smoke, API, tools, thinking, images and video, prefix reuse) and exact (a seed: the same text again; greedy: alone = four at once), needle 3/3 at 998,112 tokens; KV pool 10.2 GiB a node ≈ 3.2M tokens (1M a request), prefix checkpoints P146, copy drafts P168
