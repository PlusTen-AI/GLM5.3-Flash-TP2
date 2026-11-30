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
DRAFTS = 0

# MODEL: engine binding methods (no arguments) called after eng.init, in this order, before draft_init and the KV pool
# — through the command link on rank 0 (rank 1 replays them); e.g. host-resident tables, a second weight set.
INIT_CALLS = ()

# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
ENGINE_GIB = 0.0    # the rank's weights + workspaces at a 4096-row chunk (estimate, then re-measure with mem_report)
CHUNK_GIB = 0.0     # + this much per 4096 chunk rows above 4096 (activations, FFN scratch)
TOKEN_BYTES = 0.0   # growing-cache bytes a token on one rank (every cache that grows with the position, TP-split)
SLOT_BYTES = 0      # fixed cache bytes a slot on one rank (rings, windows: whatever does not grow with the position)
MEM_GROUPS = []     # [(label, (tensor_table block names, ...)), ...]


def engine_gib(chunk):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + max(0, chunk - 4096) * CHUNK_GIB / 4096
