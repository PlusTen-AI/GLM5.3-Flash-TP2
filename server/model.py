"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). A new engine fills in every MODEL: item from its docs/model.md and its engine binding. Import has
no side effects, stdlib only."""

# MODEL: the banner's engine name (e.g. the model's short display name).
NAME = "zai-org/GLM-5.3-Flash"

# MODEL: the model's positions (config.json max_position_embeddings); server.context must be within it.
MAX_CONTEXT = 1048576

# MODEL: drafts a round of the model's drafter (its block − 1; vLLM's num_speculative_tokens). 0 = no drafter: the
# server decodes plainly whatever decode.draft says. Every slot verifies up to DRAFTS + 1 rows a round, so the engine
# keeps logits for slots × (DRAFTS + 1) rows. With a drafter the binding has draft_init() (called after INIT_CALLS).
DRAFTS = 5          # the MTP chain at most (official recipe 5) for P684 spec_adapt: a round of one sequence drafts by its
                    # stopping rule (1 … 5), rounds of ≥ 2 and greedy ones 2 (SpecRule::fixed; P684 off: all 5)
# MODEL: which drafter (engine/src/model: "mtp" = the checkpoint's MTP layer, model/mtp; "dflash" = the DFlash2 block
# drafter incoai/GLM-5.3-Flash-DFlash2 beside the checkpoint, model/dflash — official 7 drafts, block 8; DRAFTS then
# counts its mask rows, ≤ 15). Passed to the binding's init (server/main.py).
DRAFTER = "mtp"

# MODEL: rows of one sequence in one verify step at most (the engine's kMaxSeqRows): decode.copy_rows must stay within
# it. GLM-5.3: 16, the KDA layers' verify records (kernels/kda kKdaRecRows: the last token + up to 15 drafts).
VERIFY_ROWS = 16

# MODEL: the drafter draws its drafts from its own distribution when a sequence samples (T > 0): the engine verifies
# such drafts whole (a verify length chosen from their content would bias them) and a round's cap cuts only the emitted
# tokens (core/spec round). The server's count of verified drafts follows that rule. The MTP: yes.
PROB_DRAFTS = True

# MODEL: engine binding methods (no arguments) called after eng.init, in this order, before draft_init and the KV pool
# — through the command link on rank 0 (rank 1 replays them); e.g. host-resident tables, a second weight set.
INIT_CALLS = ("vision_init",)  # the vision tower (engine/src/model/vision.h): rank 0 (the table's own:0), rank 1 nothing
# (the drafter is made at init: its caches are declared with the target's)

# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
# GLM-5.3-Flash (engine/src/model/model.cc, load_plan.md; estimates until mem_report re-measures them):
#   weights 86.8 (experts 79.7 with the decoded E4M3 scales) + drafter 1.9 (layer 45 as stored: W4A16 experts, MXFP8
#   kv_b, the target's lm_head; P601 adds a 0.17 NVFP4 head copy)
#   + at a 4096-row chunk: activations ~330 KB a row (1.3) + MoE scratch 82 KB a row (0.33) + the indexer's select
#   workspace (fixed, ≤ 1.0) + GEMM / mHC / MLA workspaces (0.1) + CUDA context, graphs, RDMA staging (1.4)
ENGINE_GIB = 93.0
# rank 0 (the head, where this check runs): the vision tower — weights 0.36 + workspaces at 32,768 patches a call 0.50
# (engine/tests/test_vision.py 11-30: 0.86 GiB); rank 1 holds none of it
VISION_GIB = 0.86
CHUNK_GIB = 1.7     # ~425 KB a row: activations, MoE scratch, mHC partials, GEMM act-quant
# growing caches a token a rank, split by position (a 256-token page on rank (t / 256) % 2, the indexer's pages; boss 11-30):
# MLA latent rows FP8 (upstream SM120 fp8_ds_mla, kv_lora 512 / rope 0: 512 e4m3 + 4 fp32 scales = 528 B) × 11 layers
# / 2 = 2,904 + indexer pooled keys 132 B per 4 tokens × 11 / 2 = 181.5 + the drafter's layer (528 + 33) / 2 = 280.5
TOKEN_BYTES = 3366.0
# fixed a slot a rank: KDA S + conv (2,170,880 B) and the verify records (16 × 73,728 B) × 34 layers + the indexer
# rings (8 KiB) × 12 layers
SLOT_BYTES = 34 * (2170880 + 16 * 73728) + 12 * 8192
MEM_GROUPS = [("vision (rank 0)", ("visual",)), ("experts", ("expert",)), ("kda", ("kda",)),
              ("dsa + indexer", ("dsa", "indexer")),
              ("shared + router + dense", ("shared", "router", "dense")), ("mhc + norms", ("mhc", "layernorm", "norm")),
              ("embed + lm_head", ("embed", "lm_head")),
              ("drafter", ("mtp_head", "mtp_layernorm", "mtp_dsa", "mtp_indexer", "mtp_router", "mtp_expert",
                           "mtp_shared"))]

def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (rank 0 with the vision tower)."""
    return ENGINE_GIB + (VISION_GIB if rank == 0 else 0.0) + max(0, chunk - 4096) * CHUNK_GIB / 4096
