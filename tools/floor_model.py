"""floor model block — GLM-5.3-Flash (tools/floor.py reads it; engine/src/model/layer.cc has the op names).
Per rank (TP2): routed experts NVFP4 (codes + the decoded E4M3 scales, 1/8 of the codes), KDA / DSA / dense / lm_head
as stored (MXFP8 / FP8 block / bf16), the KDA states (S fp32 2 MiB a layer a sequence, read + written once a step),
the MLA latent rows a row attends that this rank owns (≤ 2051 a row, half by position, fp8_ds_mla 528 B; all 64 heads),
the indexer's pooled keys of this rank (132 B per 4 tokens, half by position), the step's collectives (two bf16
all-reduces a layer + the embedding's; per DSA layer the candidate all-gather, the q_lat all-gather and the partial
exchange, 32 KiB a row each; the logits gather)."""
import re

NAME = "GLM-5.3-Flash"
STAGES = ["kda", "dsa", "mla", "indexer", "mhc", "moe", "dense", "head", "collectives"]
TOP_K = 8
DRAFT_ROWS = 1
H, VOCAB, TP = 4096, 154880, 2
KDA_LAYERS, DSA_LAYERS, LAYERS = 34, 11, 45

PARTS = {"embed": "head", "mhc.embed": "mhc", "mhc.ffn": "mhc", "mhc.attn": "mhc", "head.mhc": "mhc",
         "head.lm": "head", "moe": "moe", "moe.route": "moe", "sh.gu": "moe", "sh.down": "moe", "dense.gu": "dense",
         "dense.down": "dense"}
for n in ("qkv", "b", "fa", "fb", "ga", "gb", "bfg", "fgb", "core", "o"):
    PARTS["kda." + n] = "kda"
for n in ("qkva", "norm", "qb", "o"):
    PARTS["dsa." + n] = "dsa"
for n in ("absorb", "attn", "vup", "store"):
    PARTS["mla." + n] = "mla"
for n in ("wq", "wk", "q", "pool", "sel", "merge"):
    PARTS["idx." + n] = "indexer"
for n in list(PARTS):
    PARTS[n + " coll"] = "collectives"
DRAFT_STAGE = "drafting"

BLOCK = {"kda": "kda", "dsa": "dsa", "indexer": "indexer", "router": "moe", "shared": "moe", "dense": "dense",
         "mhc": "mhc", "layernorm": "mhc", "norm": "head", "lm_head": "head"}


def uses(r):
    b, n = r["block"], r["name"]
    if b == "visual" or b.startswith("mtp"):
        return []
    if b == "expert":
        if not n.endswith(".weight"):
            return []  # csf planes are read at load; the decoded E4M3 scales: scale 1.125 on the codes
        e = int(re.search(r"experts\.(\d+)\.", n).group(1))
        return [dict(stage="moe", kind="x", expert=(r["layer"], e), scale=1.125)]
    if b == "embed":
        return [dict(stage="head", kind="g")]
    if b == "dsa" and "kv_b_proj" in n:
        return [dict(stage="mla")]
    if b in BLOCK:
        return [dict(stage=BLOCK[b])]
    raise SystemExit(f"[floor] {n}: block {b} has no use")


def extra(step, M, B, ctx):
    if step != "verify":
        return []
    T = M * B
    keys = min(ctx + M, 2051)
    pools = (ctx + M) / 4 / TP
    return [
        dict(stage="kda", what="KDA states", bytes=KDA_LAYERS * B * 2 * (32 * 128 * 128 * 4)),
        dict(stage="mla", what="latent rows (own half, fp8)", bytes=DSA_LAYERS * T * keys / TP * 528,
             flops=DSA_LAYERS * T * keys / TP * 64 * 512 * 2 * 2),
        dict(stage="indexer", what="pooled keys", bytes=DSA_LAYERS * B * pools * 132,
             flops=DSA_LAYERS * T * pools * 32 * 128 * 2),
        dict(stage="collectives", what="all-reduces", calls=2 * LAYERS + 1, link=(2 * LAYERS + 1) * T * H * 2),
        dict(stage="collectives", what="candidates", calls=DSA_LAYERS, link=DSA_LAYERS * T * 512 * 8),
        dict(stage="collectives", what="q_lat + partials", calls=2 * DSA_LAYERS, link=DSA_LAYERS * T * (2 * 32768 + 128)),
        dict(stage="collectives", what="logits", calls=1, link=T * VOCAB // TP * 4),
    ]
