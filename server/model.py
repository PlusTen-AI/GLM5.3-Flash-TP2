"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). A new engine fills in every MODEL: item from its docs/model.md and its engine binding. Import has
no side effects, stdlib only."""

# MODEL: the banner's engine name (e.g. the model's short display name).
NAME = "zai-org/GLM-5.3-Flash"

# MODEL: the model's positions (config.json max_position_embeddings); server.context must be within it.
MAX_CONTEXT = 1048576

# MODEL: ranks (cluster.world) the engine builds for — init(cfg) fails for any other world (docs/iface.md §3). The
# model's own code (head / vocabulary halves, position owners) is written for these.
WORLDS = (2,)

# MODEL: drafts a round of the model's drafter (its block − 1; vLLM's num_speculative_tokens). 0 = no drafter: the
# server decodes plainly whatever decode.draft says. Every slot verifies up to DRAFTS + 1 rows a round, so the engine
# keeps logits for slots × (DRAFTS + 1) rows. With a drafter the binding has draft_init(kind, args) (after INIT_CALLS).
DRAFTS = 7          # the most drafts a round any drafter here makes: the DFlash2 block's 7 (patch 3301 dflash2), for a
                    # sequence the chooser gives it (P3309 / P3310: any reply, any round size). The MTP chain drafts
                    # MTP_DRAFTS at most (P684 spec_adapt: by its stopping rule, 1 … 5; a greedy one too — P809
                    # spec_greedy, off: 2; rounds of ≥ 2 sequences by the rule on a chain of 2 … 5 with P3310, else 2 —
                    # SpecRule::fixed; P684 off: all 5) — the MTP alone when the block drafter is off or its files are
                    # missing.
                    # The server reads each round's count from the engine (spec_verified): nothing here depends on
                    # which drafter or rule chose it
MTP_DRAFTS = 5      # the MTP's own drafts a round (the official recipe's count; init's cfg.extra mtp_drafts)
# MODEL: which drafter (engine/src/model: "mtp" = the checkpoint's MTP layer, model/mtp — with patch 3301 dflash2 the
# DFlash2 block drafter incoai/GLM-5.3-Flash-DFlash2 is loaded beside it and drafts the one-sequence rounds the
# chooser gives it (patch 3302 draft_pick; model/dfl_pick.cc); "dflash" = the block drafter alone, model/dflash —
# official 7 drafts, block 8; DRAFTS then counts its mask rows, ≤ 15). init's cfg.draft.kind and draft_init's kind
# (server/main.py).
DRAFTER = "mtp"

# MODEL: rows of one sequence in one verify step at most (the engine's kMaxSeqRows): decode.copy_rows must stay within
# it. GLM-5.3-Flash: 13 — the indexer's ring keeps 16 positions, of which an open pool may still need 3 (kernels/indexer
# IdxSeq: a step of ≤ 13 rows may be rolled back); the KDA layers' verify records would take 16. A longer verify that
# keeps too few rows leaves a wrong pooled key behind (12-12: a 16-row copy round that kept one row).
VERIFY_ROWS = 13

# MODEL: the drafter draws its drafts from its own distribution when a sequence samples (T > 0): the engine verifies
# such drafts whole (a verify length chosen from their content would bias them) and a round's cap cuts only the emitted
# tokens (core/spec round). The server's count of verified drafts follows that rule. The MTP: yes.
PROB_DRAFTS = True

# MODEL: engine binding methods (no arguments) called after eng.init, in this order, before draft_init and the KV pool
# — through the command link on rank 0 (the other ranks replay them); e.g. host-resident tables, a second weight set.
INIT_CALLS = ("vision_init",)  # the vision tower (engine/src/model/vision.h): rank 0 (the table's own:0), rank 1 nothing
# (the drafter is made at init: its caches are declared with the target's)


# tests (engine/tests: ext.prompts): GLM's runs have no prompts.json — the reference dump's 64-token prompt ids
# (tools/ref glm53f_ref.chat_prompt) stand for both test texts
PROMPTS_FALLBACK = "/work/dumps/ref/meta.json"
# tests (engine/tests/conc_prof.py): the drafter's stage names (chk points) start with these — the MTP's mtp.*, the
# DFlash2 drafter's dfl.* — and the request's thinking switch (GLM's template thinks)
DRAFT_PREFIXES = ("mtp.", "dfl.")
CHAT_THINKING = True
# tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why (init: read at the engine's
# start; load: read when the weights load and the copy it chose is the only one; server: the scheduler's). The rest of
# patches.def is switched in one process (P013 / P2015: their copies are loaded with the base's, so both paths stay).
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect without P708 (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (model.cc: the pool made at start)",
    "lin12_prefill": "load (the prefill linears' bf16 copy is not uploaded)",
    "lin12_dec": "load (weights_glm.cc: which projections get a 12-bit copy; P013 switches the reads)",
    "moe_scale4": "load (kernels/moe: the experts' scales kept compressed only)",
    "mtp_nvfp4_head": "load (model.cc: the draft head chosen at start)",
    "dflash_w4": "load (model.cc: the DFlash2 drafter's copies)",
    "dflash2": "init (model.cc: the second drafter loaded at start)",
    "draft_pick": "init (model/dfl_pick.cc: the chooser made at start)",
    "copy_draft": "server (scheduler: copy drafts)",
    "verify_cost": "server (scheduler: VerifyCost)",
}
# tests (conc_prof.py 'dth=NAME'): core/spec.h's θ = λ · ΔT / 1000 for the block drafter's stopping thresholds (th_j = θ /
# r_j) — λ 52.3 tok/s (the default's three RigMark contents pooled, 12-12), ΔT 6.2 ms a verify row → 0.324. The same
# constant as engine/src/model/dfl_pick.cc
DTH_THETA = 0.324
# tests (patch_screen.py): drafts a sequence in its c 1 / c 4 verify steps — P684's rule: one sequence up to DRAFTS,
# rounds of ≥ 2 sequences SpecRule::fixed (2)
SCREEN_DRAFTS = (5, 2)


def draft_args(S):
    """draft_init's args (docs/iface.md §1.2). GLM: none (P684's thresholds: XX_SPEC_TH, core/spec)."""
    return {}


def init_extra(S):
    """init's cfg.extra. GLM: draft_dir — the DFlash2 checkpoint (empty: XX_DFLASH_DIR, the folder of XX_DFLASH2 — the
    launcher's mount, EXTRA_FILES below — else beside the checkpoint); mtp_drafts — the MTP's own drafts a round."""
    return {"draft_dir": "", "mtp_drafts": MTP_DRAFTS}


# The DFlash2 block drafter (patch 3301 dflash2): incoai/GLM-5.3-Flash-DFlash2, bf16, beside the checkpoint folder
# (paths.dflash2 / paths.dflash2_config override the files). server/control.py's extra files: fetched with the
# checkpoint (./start.sh download), sha256-checked, mounted read-only at /dflash2/<file> and named in G53_DFLASH2 (the
# engine reads the folder of that file); a node without them starts with the patch off — the MTP alone, as before.
# "check": ./start.sh check's line for the folder (present / missing → MTP only); "tag": the start's one [draft] line.
DFLASH2 = ("incoai/GLM-5.3-Flash-DFlash2", "6cc6c481eee930a5139619ed919f78726371adbc", "GLM-5.3-Flash-DFlash2")
EXTRA_FILES = (
    {"what": "DFlash2 drafter", "repo": DFLASH2[0], "rev": DFLASH2[1], "file": "model.safetensors",
     "bytes": 2342169800, "sha256": "b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac",
     "dir": DFLASH2[2], "path_key": "dflash2", "mount": "/dflash2", "env": "DFLASH2", "patch": "dflash2",
     "off": "MTP only", "tag": "draft", "check": "drafter",
     "note": "the block drafter's weights, bf16"},
    {"what": "DFlash2 drafter config", "repo": DFLASH2[0], "rev": DFLASH2[1], "file": "config.json",
     "bytes": 1273, "sha256": "c4aeac0101196a6e26705b34c45230bcd0c7c68ee2d2d1efdb242087f3712573",
     "dir": DFLASH2[2], "path_key": "dflash2_config", "mount": "/dflash2", "env": "DFLASH2_CONFIG", "patch": "dflash2",
     "off": "MTP only", "tag": "draft", "check": "drafter",
     "note": "the block drafter's config.json"},
)


# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
# GLM-5.3-Flash (engine/src/model/model.cc, load_plan.md; estimates until mem_report re-measures them):
#   weights 86.8 (experts 79.7 with the decoded E4M3 scales) + drafter 1.9 (layer 45 as stored: W4A16 experts, MXFP8
#   kv_b, the target's lm_head; P801 adds a 0.17 NVFP4 head copy)
#   + at a 4096-row chunk: activations ~330 KB a row (1.3) + MoE scratch 82 KB a row (0.33) + the indexer's select
#   workspace (fixed, ≤ 1.0) + GEMM / mHC / MLA workspaces (0.1) + CUDA context, graphs, RDMA staging (1.4)
ENGINE_GIB = 93.0
# rank 0 (the head, where this check runs): the vision tower — weights 0.36 + workspaces at 32,768 patches a call 0.50
# (engine/tests/test_vision.py 11-30: 0.86 GiB); rank 1 holds none of it
VISION_GIB = 0.86
CHUNK_GIB = 1.7     # ~425 KB a row: activations, MoE scratch, mHC partials, GEMM act-quant
# growing caches a token a rank, split by position (a 256-token page on rank (t / 256) % 2, the indexer's pages; decided 11-30):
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

# (server/control.py) ./start.sh download <variant> --set paths.weights=<its own folder>: other weight sets — name →
# (what, pinned commit, GiB fetched, repository). ablit: the stock checkpoint with a refusal-direction edit of 44
# matrices (o_proj and the shared experts' down_proj, layers 15–36, in their own FP8-block / MXFP8 formats); its other
# 40 weight files are the stock ones byte for byte (SHARED), so with the stock folder beside it only 2 files (8.2 GB)
# come over the network.
VARIANTS = {
    "ablit": ("abliterated: Huihui's refusal-direction edit re-applied to the stock weights",
              "5c15d09158c533cc9064bb29c620a7d543e12777", 8, "Piecrust/GLM-5.3-Flash-FP4-Abliterated"),
}
# files that are the same (LFS oid) in the stock checkpoint and every variant — name → (bytes, sha256); hardlinked from
# a sibling checkpoint folder (<paths.weights>/../*/) whose copy has that sha256 instead of downloaded again
SHARED = {
    "model-00001-of-00040.safetensors": (4294380516, "6d2fcce2097ab08926290ff099b792c688a9eb014a6963ba201e6f6c18767730"),
    "model-00002-of-00040.safetensors": (398331164, "abe5800514c86b4fe57a9f8419a1343460c5459495f626a15c143c077f0eed59"),
    "model-00005-of-00040.safetensors": (1204588600, "fa93cdc2b83135bfd48c38a88e5d9299132e8b0d919ed2e68343fce8c7f1c844"),
    "model-00006-of-00040.safetensors": (3386693718, "7f36a0aebce974e605a66c07c10963671753823640e8d54584a98fd04578414a"),
    "model-00007-of-00040.safetensors": (3386630980, "08cf34e007f01060b73d63b9e73e3fb7429aef998e61bb521d927a5e1c836ca4"),
    "model-00008-of-00040.safetensors": (3386784380, "27665caafba3db19034967c9f6c91e9614c0b71270a2a5983131ff845b34c66a"),
    "model-00009-of-00040.safetensors": (3386714856, "6fefef9818a88957a172129075db03351ff8705f912d187439650b548e882d1f"),
    "model-00010-of-00040.safetensors": (3386642180, "618704500d946c3c573e9eca8ca74f0395139e190a76687feff6930201c32c02"),
    "model-00011-of-00040.safetensors": (3386705796, "e79fd0c2161ffd83b02aba108713a0864959e26cb36cedaca5c1fecd1328d29b"),
    "model-00012-of-00040.safetensors": (3386704188, "cc3ce32db330f4edaed1a814da5709e816b2b5874c582124cb2a319c123f0fb5"),
    "model-00013-of-00040.safetensors": (3386634084, "e44d1253f3fa790150f3c869c3fd04d692c08fcf29f54e9ed0f86f1e3804f44e"),
    "model-00014-of-00040.safetensors": (3386785778, "b9242f5c32541c58f9e9850091664f7359c6d4536254c5f808b68f133487404f"),
    "model-00015-of-00040.safetensors": (5080037446, "856b041abe136f7bdf624df0e3f816999020e0ceaa44339f8f914cfe6423686c"),
    "model-00016-of-00040.safetensors": (5080062512, "4cc6b1eca1fd60ef05f4ed8b58fc31fc852fde068544fc1e06badcfae51e9dba"),
    "model-00017-of-00040.safetensors": (5080033556, "2dc2ef526eccd2dc1df753aa6c22529a12340270b241f6429d915d43c8ffaf37"),
    "model-00018-of-00040.safetensors": (5080002106, "e1fa1a86341b82892fb5ed234ad82d7836d3fcf004675a000e366116a423144c"),
    "model-00019-of-00040.safetensors": (5080044836, "49ed0fd14feeb265c8c80e68b007feb6612f220b17cd7bec0382cf4fccdedad3"),
    "model-00020-of-00040.safetensors": (5080015448, "36d13ead5eff2bebc082ea8bfff2cd7952249e3d464e4691f5b33a7334095da8"),
    "model-00021-of-00040.safetensors": (5080033720, "be455e23d8170063b8ac2d22be604e71594fe72755c36b31272253cf8f94447c"),
    "model-00022-of-00040.safetensors": (5080007626, "7f7a0f6aeea5a2ff95b7c2f993675eca757cb3bd7e0ed9876850f73c0c640393"),
    "model-00023-of-00040.safetensors": (5080036888, "18d7db72e3737476c604f6f23615318158e91026226eafcc3975d23293e36bbe"),
    "model-00024-of-00040.safetensors": (5079998124, "937b0331965662e4d53e7266006bf9268dcf6e511354486396eb2e1cd1e1fce5"),
    "model-00025-of-00040.safetensors": (5080015080, "522b327ece804e547f601a266be74cbdd4dfbc2938419052d43a5e1283ba94f5"),
    "model-00026-of-00040.safetensors": (5080002452, "fa5956b9758a382ff3a63a5c4625dd2a876183a8f6083bac1b665a7eb93903e1"),
    "model-00027-of-00040.safetensors": (5080025960, "3e2b7685470b601aceebe226b26b52464fa40d74b9b346af337d45e8faacc1cc"),
    "model-00028-of-00040.safetensors": (5080010694, "83df1ae7d43eaf70b29fec3194851cb924775b8671440ed02ff2ac066cbaf7e5"),
    "model-00029-of-00040.safetensors": (5080031820, "223f763f1a1569d664f3e00641043bd6a0a0fe6c7881126620ef0183235fd5cd"),
    "model-00030-of-00040.safetensors": (5080122474, "36e81695f6ddab8108aeb7479b7015a21b8ddb9057b4375527c13fb29af38392"),
    "model-00031-of-00040.safetensors": (5080041150, "697493ca2ce3f7fc975aaf9d8e65a2b373a2b4331035a4f5379ee4904688c73f"),
    "model-00032-of-00040.safetensors": (5080082340, "1967e72e60ed152b39ab0d951a3c524a885c6c2fb760e55688a08ccf197ae30b"),
    "model-00033-of-00040.safetensors": (5080023370, "3896f4b763903405bfdf37249296bb05f525ca2134541dab7ea91c5513047a1c"),
    "model-00034-of-00040.safetensors": (5079989500, "50d2cd8d608d3b8c59bd4c654275d6f840cd7598aeb42a2a5da8db75ae5c8b4d"),
    "model-00035-of-00040.safetensors": (5080032548, "27ba1ee0f211a331fff5221ffe5f00b06eeb002f1865ae8d4fd8335d2c7f4c8c"),
    "model-00036-of-00040.safetensors": (5080044714, "b6954778ce40d39efce3a07c01e1d245e757a701d72ead7a73e48fc2a57cbddd"),
    "model-00037-of-00040.safetensors": (5080045746, "2a956ea3bd9468184565c5e94211c663bd401b3c1c57da08e96d5fd2b49419d9"),
    "model-00038-of-00040.safetensors": (5080051898, "c12da94d3c1642f5ec34d1c1f573d193c75818bfc13b4774954cbd1ec9bfb646"),
    "model-00039-of-00040.safetensors": (5080035462, "5262d01f162e665c5da0f4e841d450e2396b4e45727b704c0ac1e514e287e7a9"),
    "model-00040-of-00040.safetensors": (5080022666, "73342fa305b49ec6677423b090479bbd8d021cd7e9f0afc27c2eeaa0b678dc23"),
    "model-inputscales.safetensors": (4726696, "d3dd6c79b081f1b61bd13a9354a0753f5b0406e3a4e8de05c45ff5c74e56ef1b"),
    "tensors/native-QB.safetensors": (753692264, "3911ecc99b3a22a882b6cd892e7d948f099d069e61915dcfaa67b2cce00ffd41"),
}
# MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights 86.8 + runtime ≈ 5 + a 1M
# request's caches 6.2 (engine/src/model/load_plan.md) ≈ 100. 0 = not checked.
NEED_MEM_GIB = 100
# the checkpoint's weight files: the shards and the input scales in its folder, native-QB in tensors/
WEIGHT_GLOBS = ("*.safetensors", "tensors/*.safetensors")


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (rank 0 with the vision tower)."""
    return ENGINE_GIB + (VISION_GIB if rank == 0 else 0.0) + max(0, chunk - 4096) * CHUNK_GIB / 4096


# (checks/server_check.py) the media the model reads; the 448×224 test image's prompt rows (the processor: 128)
MEDIA = ("image", "video")
IMAGE_ROWS = 128
# the template's own ways to turn thinking off: it has no off switch (its reasoning_effort is low / high / max, anything
# else renders as max) — the server's off is the closed think block, so the template's own variable carrying none is
# the one more form
THINK_OFF = (("kwargs reasoning_effort none", {"chat_template_kwargs": {"reasoning_effort": "none"}}),)
# a next turn reads none of the first prompt again: the template keeps the reply's reasoning (clear_thinking false, its
# default), so the history continues past the prompt's end (P146's prompt-end checkpoint at the least)
REUSE_SHORT = 0
