#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for the GLM-5.3-Flash FP4-Local checkpoint. Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv> [--headers DIR] [--expect-count N] [--expect-total B]
  --headers DIR: read the index, config.json and every shard's header from DIR instead of the checkpoint
                 (<file with / as _>.hdr.json + .len (the 8-byte header length) + .size (file bytes))

Reads model.safetensors.index.json + every shard header (8-byte LE length + JSON) and writes one row per tensor,
sorted by (file, offset), then a summary next to it (<out>.summary.txt: the checks, bytes by block and format, GiB a
rank, one layer of each kind):
  name file offset nbytes dtype shape layer block part expert fmt kind tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer 0–44, 45 = the MTP layer (config num_hidden_layers + 0), -1 = model-global, v = vision tower
  block   embed lm_head norm · layernorm mhc kda dsa indexer router expert shared dense (decoder layers) ·
          mtp_head mtp_layernorm mtp_dsa mtp_indexer mtp_router mtp_expert mtp_shared (layer 45) · visual
  part    the name after the block's prefix (e.g. gate_proj.weight_scale.csf32_codes); expert = routed id or -1
  fmt     the module's format from quantization_config.quantized_layers: nvfp4_csf (NVFP4, csf_32x2_v1 scales),
          nvfp4_w4a16 (NVFP4, plain E4M3 scales: the MTP experts, the vision MLP), mxfp8 ([1,32] E8M0 scales),
          fp8_pb (FP8_PB_WO, [128,128] fp32 scales); else from the dtype (bf16, fp32)
  kind    weight · scale · scale_2 (NVFP4 fp32 global) · input_scale (NVFP4 activation calibration) ·
          csf_bases / csf_codes / csf_page_bases / csf_offsets / csf_exceptions (one csf_32x2_v1 scale plane) · tensor
  tp      TP = 2 placement, read by engine/src/core/weights.cc (rules in weights.h):
            rep · own:k · d<k> (dim k halved) · heads:… · rng:… · skip
  lin     a linear's split, the same on all its parts: out (output features) | in (input features) | rep; '-' else

TP = 2 plan (as upstream vLLM 1b9e16f glm5next: common/kda.py, common/attention.py, common/mtp.py, common/model.py,
FusedMoE; docs/model.md):
  embed            vocab half a rank (d0, 77,440 rows; VocabParallelEmbedding: masked lookup + bf16 all-reduce, exact)
  lm_head          vocab half (out), fp32 logits gathered
  KDA (34 layers)  q/k/v/b/f_b/g_b split by heads (out: 32 of 64 heads, 4096 channels), f_a/g_a replicated (rank-128
                   low-rank inputs), conv1d / dt_bias / A_log by heads (d0), o_norm replicated, o_proj in-split
  DSA (11 + MTP)   q_a / kv_a (+ their norms) replicated, q_b / kv_b by heads (out: 32 of 64), o_proj in-split
  indexer          replicated (wq_b, wk, weights_proj, k_norm, kpool gate / ape); the selection splits by position
  routed experts   intermediate halved: gate/up out (1024 of 2048 rows), down in (1024 of 2048 columns). csf
                   planes are read whole on both ranks (tp rep), decoded to E4M3 [rows, K/16] at load
                   (engine/src/model/csf.h) and this rank's half kept (by lin); input_scale replicated (fp32 scalars:
                   W4A4 reduces them to one gate/up and one down scale a layer, kernels/moe); the MTP experts' skipped
                   (W4A16)
  shared expert    like a routed one (FP8 [128,128] blocks: 1024 = 8 blocks a rank)
  dense (0–2)      intermediate 12288 → 6144 a rank
  router, mHC, norms, MTP eh_proj / enorm / hnorm / shared_head.norm: replicated
  vision tower     rank 0 only (own:0; engine/src/model/vision.h): images / video are embedded on rank 0, rank 1 writes
                   zeros into those rows of its embedding partial, the bf16 all-reduce gives them exactly
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlog  # noqa: E402

COLS = "name file offset nbytes dtype shape layer block part expert fmt kind tp lin".split()
ISZ = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "U16": 2, "I16": 2, "F16": 2,
       "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
DTF = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3", "U8": "u8", "U16": "u16", "U32": "u32"}
GIB = 1 << 30
CSF = ("bases", "codes", "page_bases", "offsets", "exceptions")
EXPECT_COUNT, EXPECT_TOTAL = 295041, 177421592008

# (regex on the name inside a decoder layer, block, rule) — first match wins. rule: out | in | rep for a linear's
# parts (format_tp turns it into each part's tp), tp:<rule> for a plain tensor. KDA / DSA rules apply only on layers of
# that kind (config layer_types; the MTP layer is DSA).
LEAF = r"\.(weight|weight_scale|weight_scale_2|input_scale|weight_scale\.csf32_\w+)"
ANY = [
    (r"(input_layernorm|post_attention_layernorm)\.weight", "layernorm", "tp:rep"),
    (r"hc_(attn|ffn)_(base|fn|scale)", "mhc", "tp:rep"),
    (r"self_attn\.indexer\.(wq_b|wk|weights_proj)" + LEAF, "indexer", "rep"),
    (r"self_attn\.indexer\.(k_norm\.weight|k_norm\.bias|index_kpool_compress_ape|index_kpool_compress_gate)",
     "indexer", "tp:rep"),
    (r"mlp\.experts\.\d+\.(gate_proj|up_proj)" + LEAF, "expert", "out"),
    (r"mlp\.experts\.\d+\.down_proj" + LEAF, "expert", "in"),
    (r"mlp\.shared_experts\.(gate_proj|up_proj)" + LEAF, "shared", "out"),
    (r"mlp\.shared_experts\.down_proj" + LEAF, "shared", "in"),
    (r"mlp\.gate\.(weight|e_score_correction_bias)", "router", "tp:rep"),
]
KDA = [
    (r"self_attn\.(q_proj|k_proj|v_proj|b_proj|f_b_proj|g_b_proj)" + LEAF, "kda", "out"),
    (r"self_attn\.(f_a_proj|g_a_proj)" + LEAF, "kda", "rep"),
    (r"self_attn\.o_proj" + LEAF, "kda", "in"),
    (r"self_attn\.(q_conv1d\.weight|k_conv1d\.weight|v_conv1d\.weight|dt_bias|A_log)", "kda", "tp:d0"),
    (r"self_attn\.o_norm\.weight", "kda", "tp:rep"),
]
DSA = [
    (r"self_attn\.(q_a_proj|kv_a_proj_with_mqa)" + LEAF, "dsa", "rep"),
    (r"self_attn\.(q_b_proj|kv_b_proj)" + LEAF, "dsa", "out"),
    (r"self_attn\.o_proj" + LEAF, "dsa", "in"),
    (r"self_attn\.(q_a_layernorm|kv_a_layernorm)\.weight", "dsa", "tp:rep"),
]
DENSE = [
    (r"mlp\.(gate_proj|up_proj)" + LEAF, "dense", "out"),
    (r"mlp\.down_proj" + LEAF, "dense", "in"),
]
MTP = [
    (r"eh_proj\.weight", "head", "rep"),
    (r"(enorm|hnorm|shared_head\.norm)\.weight", "head", "tp:rep"),
]
GLOBAL = [
    (r"model\.language_model\.embed_tokens\.weight", "embed", "tp:d0"),
    (r"lm_head" + LEAF, "lm_head", "out"),
    (r"model\.language_model\.norm\.weight", "norm", "tp:rep"),
    (r"model\.visual\..+", "visual", "tp:own:0"),
]
_C = lambda L: [(re.compile(p), b, r) for p, b, r in L]  # noqa: E731
ANY, KDA, DSA, DENSE, MTP, GLOBAL = map(_C, (ANY, KDA, DSA, DENSE, MTP, GLOBAL))
RE_LAYER = re.compile(r"model\.language_model\.layers\.(\d+)\.(.+)")
RE_EXPERT = re.compile(r"mlp\.experts\.(\d+)\.(.+)")


class Model:
    """The layer kinds from config.json (text_config)."""

    def __init__(self, cfg):
        t = cfg.get("text_config", cfg)
        self.t = t
        self.n = t["num_hidden_layers"]
        self.mtp = set(range(self.n, self.n + t.get("num_nextn_predict_layers", 0)))
        self.attn = t["layer_types"]
        self.mlp = t["mlp_layer_types"]

    def rules(self, L):
        if L in self.mtp:
            return ANY + DSA + MTP
        r = ANY + (KDA if self.attn[L] == "linear_attention" else DSA if self.attn[L] == "deepseek_sparse_attention"
                   else [])
        return r + (DENSE if self.mlp[L] == "dense" else [])


def classify(name, M):
    """-> (layer, block, part, expert, rule). Unknown names fail (SystemExit), never default."""
    m = RE_LAYER.fullmatch(name)
    if m:
        L, rest = int(m.group(1)), m.group(2)
        if L >= M.n and L not in M.mtp:
            raise SystemExit(f"[table] {name}: layer {L} is neither a decoder nor an MTP layer")
        for rx, block, rule in M.rules(L):
            if rx.fullmatch(rest):
                e = RE_EXPERT.fullmatch(rest)
                part, expert = (e.group(2), int(e.group(1))) if e else (rest, -1)
                if block in ("expert", "shared"):
                    part = re.sub(r"^(mlp\.)?(experts\.\d+\.|shared_experts\.)", "", part)
                elif block == "dense":
                    part = part[4:]
                elif block in ("kda", "dsa"):
                    part = part[len("self_attn."):]
                elif block == "indexer":
                    part = part[len("self_attn.indexer."):]
                elif block == "router":
                    part = part[len("mlp.gate."):]
                return str(L), ("mtp_" if L in M.mtp else "") + block, part, expert, rule
        raise SystemExit(f"[table] {name}: no rule for '{rest}' on a {M.attn[L] if L < M.n else 'MTP'} layer")
    for rx, block, rule in GLOBAL:
        if rx.fullmatch(name):
            layer = "v" if block == "visual" else "-1"
            part = re.sub(r"^(model\.visual\.|model\.language_model\.|lm_head\.)", "", name)
            return layer, block, part, -1, rule
    raise SystemExit(f"[table] {name}: no rule")


def qmods_from(cfg):
    out = {}
    for mod, q in cfg.get("quantization_config", {}).get("quantized_layers", {}).items():
        a = q.get("quant_algo", "?").upper()
        f = {"NVFP4": "nvfp4", "W4A16_NVFP4": "nvfp4_w4a16", "MXFP8": "mxfp8", "FP8_PB_WO": "fp8_pb"}.get(a, a.lower())
        if q.get("weight_scale_encoding") == "csf_32x2_v1":
            f = "nvfp4_csf"
        elif q.get("weight_scale_encoding"):
            f += "_" + q["weight_scale_encoding"]
        out[mod] = f
    return out


def kind_of(name):
    m = re.search(r"\.weight_scale\.csf32_(\w+)$", name)
    if m:
        return "csf_" + m.group(1)
    for leaf, k in (("weight_scale_2", "scale_2"), ("weight_scale", "scale"), ("input_scale", "input_scale"),
                    ("weight", "weight")):
        if name.endswith("." + leaf):
            return k
    return "tensor"


def fmt_of(name, dtype, qmods):
    """(module format, quantized?) — the quantized module's format for its weight / scale tensors, else the dtype's."""
    parts = name.split(".")
    for k in range(len(parts) - 1, 0, -1):
        mod = ".".join(parts[:k])
        if mod in qmods:
            return qmods[mod], True
    return DTF.get(dtype, dtype.lower()), False


# the logical in-features of a linear = the weight's dim 1 × this (NVFP4 packs two values a byte)
PACK = {"nvfp4_csf": 2, "nvfp4_w4a16": 2}
# a rank's half of a split must be whole blocks: (out rows, in features)
ALIGN = {"nvfp4_csf": (32, 16), "nvfp4_w4a16": (32, 16), "mxfp8": (1, 32), "fp8_pb": (128, 128), "bf16": (1, 1),
         "fp32": (1, 1)}


def format_tp(r, lin, weights):
    """tp of one part of a linear split `lin`, with the format's checks (each half whole blocks)."""
    kind, fmt, d = r["kind"], r["fmt"], r["dims"]
    if kind == "input_scale":  # the decoder experts' NVFP4 activation scale (W4A4: one per expert and projection)
        return "rep" if fmt == "nvfp4_csf" else "skip"
    if lin == "rep" or kind == "scale_2" or kind.startswith("csf_"):
        return "rep"
    w = weights.get(r["name"].rsplit(".", 2 if kind.startswith("csf_") else 1)[0] + ".weight")
    if w is None:
        raise SystemExit(f"[table] {r['name']}: no weight for this linear")
    n, k = w[0], w[1] * PACK.get(fmt, 1)
    ao, ai = ALIGN[fmt]
    if lin == "out" and (n % 2 or (n // 2) % ao):
        raise SystemExit(f"[table] {r['name']}: out-split of {n} rows is not whole {ao}-row blocks")
    if lin == "in" and (k % 2 or (k // 2) % ai):
        raise SystemExit(f"[table] {r['name']}: in-split of {k} features is not whole {ai}-blocks")
    if fmt == "fp8_pb" and kind == "scale":
        return "d0" if lin == "out" else "d2"  # [N/128, 1, K/128, 1]
    return "d0" if lin == "out" else "d1"


READ = defaultdict(lambda: [0, 0])  # check(): bytes each rank reads from the files, by block


def csf_geometry(rows, cols):
    """(blocks, pages) of a csf_32x2_v1 plane: 32×2 blocks, 128×4 tile groups, 32 groups a page."""
    nb = (rows // 32) * ((cols + 1) // 2)
    groups = ((rows + 127) // 128) * ((cols + 3) // 4)
    return nb, (groups + 31) // 32


def check(rows):
    """gate 1: every tensor has one rule; the splits divide; the parts of a linear agree. → bytes each rank keeps,
    by block ({block: [rank 0, rank 1]}); the bytes read from the files go to READ. A csf plane is read whole on both
    ranks and kept decoded: E4M3 [rows, K/16] = 2 × its codes bytes, the half of it for a split linear."""
    G = defaultdict(lambda: [0, 0])
    READ.clear()
    lin = defaultdict(set)
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-":
            lin[re.sub(r"\.(weight|weight_scale|weight_scale_2|input_scale|weight_scale\.csf32_\w+)$", "", r["name"])].add(
                r["lin"])
        isz = ISZ[r["dtype"]]
        kind = r.get("kind", "")
        for rk in (0, 1):
            if tp == "skip":
                b = 0
            elif tp == "rep":
                b = r["nbytes"]
            elif tp.startswith("own:"):
                b = r["nbytes"] if int(tp[4:]) == rk else 0
            elif re.fullmatch(r"d\d", tp):
                k = int(tp[1:])
                if k >= len(d) or d[k] % 2:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // 2
            elif tp.startswith("heads:"):
                _, g, fl = tp.split(":")
                g, fl = int(g), [(int(x[:-1]), x[-1]) for x in fl.split(",")]
                if g * sum(n for n, _ in fl) != d[0]:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = sum(n * (g if k == "r" else g // 2) for n, k in fl) * (r["nbytes"] // d[0])
            elif tp.startswith("rng:"):
                a = [int(x) for x in tp[4:].split(",")]
                b = (a[rk + 1] - a[rk]) * (r["nbytes"] // d[0])
            else:
                raise SystemExit(f"{r['name']}: rule {tp}")
            READ[r["block"]][rk] += b
            if kind.startswith("csf_"):  # kept decoded, the staging freed
                b = 0 if kind != "csf_codes" else 2 * r["nbytes"] // (2 if r["lin"] in ("out", "in") else 1)
            G[r["block"]][rk] += b
        if r["nbytes"] != isz * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    return G


def read_headers(ckpt, hdr_dir, files):
    """{file: (header dict, data base, file size)} from the shards or from a header cache."""
    out = {}
    for f in files:
        if hdr_dir:
            b = os.path.join(hdr_dir, f.replace("/", "_"))
            n = struct.unpack("<Q", open(b + ".len", "rb").read(8))[0]
            h = json.load(open(b + ".hdr.json"))
            size = int(open(b + ".size").read().strip()) if os.path.exists(b + ".size") else -1
        else:
            p = os.path.join(ckpt, f)
            if not os.path.isfile(p):
                qlog.fail("table", f"missing shard {f}")
            with open(p, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            size = os.path.getsize(p)
        h.pop("__metadata__", None)
        out[f] = (h, 8 + n, size)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt", help="checkpoint dir (model.safetensors.index.json, config.json, the shards)")
    ap.add_argument("out", help="TSV path; the summary goes to <out>.summary.txt")
    ap.add_argument("--headers", default="", help="read index, config and shard headers from this cache dir")
    ap.add_argument("--expect-count", type=int, default=EXPECT_COUNT)
    ap.add_argument("--expect-total", type=int, default=EXPECT_TOTAL)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    summ_path = re.sub(r"\.tsv$", "", a.out) + ".summary.txt"
    summ = []

    def say(fn, tag, msg):  # screen: warnings / failures only; everything goes to the summary file
        summ.append(f"[{tag}] {msg}")
        if fn in (qlog.warn, qlog.fail):
            fn(tag, msg)

    src = a.headers or a.ckpt
    ixp = os.path.join(src, "model.safetensors.index.json")
    idx = json.load(open(ixp if os.path.exists(ixp) else os.path.join(src, "index.json")))
    wmap, total_meta = idx["weight_map"], int(idx.get("metadata", {}).get("total_size", -1))
    cfg = json.load(open(os.path.join(src, "config.json")))
    M = Model(cfg)
    qmods = qmods_from(cfg)
    summ.append(f"[table] {a.ckpt}{' (headers ' + a.headers + ')' if a.headers else ''} · {len(wmap)} index entries · "
                f"{len(qmods)} quantized modules")

    files = sorted(set(wmap.values()))
    H = read_headers(a.ckpt, a.headers, files)
    on_disk = set()
    if not a.headers:
        for p in glob.glob(os.path.join(a.ckpt, "*.safetensors")) + glob.glob(os.path.join(a.ckpt, "*", "*.safetensors")):
            on_disk.add(os.path.relpath(p, a.ckpt))
    extra_files = sorted(on_disk - set(files))

    # ---- rows ----
    # A tensor the index maps to another file is overridden there: no row, but its bytes count for overlap / cover.
    rows, shadow, unq = [], [], []
    for f in files:
        h, base, _ = H[f]
        for name, t in h.items():
            a0, a1 = t["data_offsets"]
            if name in wmap and wmap[name] != f:
                shadow.append(dict(name=name, file=f, _a0=a0, _a1=a1))
                continue
            layer, block, part, expert, rule = classify(name, M)
            fmt, quant = fmt_of(name, t["dtype"], qmods)
            kind = kind_of(name) if quant or rule in ("out", "in", "rep") else "tensor"
            if not quant and t["dtype"] in ("U8", "F8_E4M3", "U16", "U32"):
                unq.append(name)
            rows.append(dict(name=name, file=f, offset=base + a0, nbytes=a1 - a0, dtype=t["dtype"], dims=t["shape"],
                             shape="x".join(map(str, t["shape"])) or "-", layer=layer, block=block, part=part,
                             expert=expert, fmt=fmt, kind=kind, _rule=rule, _a0=a0, _a1=a1))
    weights = {r["name"]: r["dims"] for r in rows if r["kind"] == "weight"}
    for r in rows:
        rule = r.pop("_rule")
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
        else:
            r["tp"], r["lin"] = format_tp(r, rule, weights), rule
    rows.sort(key=lambda r: (r["file"], r["offset"]))

    # ---- checks ----
    bad, nchk = [], [0]

    def chk(tag, cond, good, fail):
        nchk[0] += 1
        if cond:
            say(qlog.ok, tag, good)
        else:
            bad.append(tag)
            say(qlog.warn, tag, fail)

    miss = [n for n, f in wmap.items() if n not in H[f][0]]
    extra = sum(1 for f in files for n in H[f][0] if n not in wmap)
    chk("index", not miss and not extra and not extra_files,
        f"{len(wmap)}/{len(wmap)} index entries found in their shard header · no extra header tensors or shards"
        + (f" · {len(shadow)} tensors overridden by another file" if shadow else ""),
        f"{len(miss)} index entries missing from their shard (e.g. {miss[:1]}) · {extra} header tensors not in index"
        f" · unreferenced shards {extra_files}")
    ovl, gaps, gap_b, tail = 0, [], 0, []
    by_file = defaultdict(list)
    for r in rows + shadow:
        by_file[r["file"]].append(r)
    for f, rs in by_file.items():
        rs.sort(key=lambda r: r["_a0"])
        end = 0
        for r in rs:
            if r["_a0"] < end:
                ovl += 1
            elif r["_a0"] > end:
                gaps.append(f"{f} gap [{end}, {r['_a0']}) {r['_a0'] - end} B before {r['name']}")
                gap_b += r["_a0"] - end
            end = max(end, r["_a1"])
        if H[f][2] >= 0 and H[f][1] + end != H[f][2]:
            tail.append(f"{f} data end {H[f][1] + end} != file size {H[f][2]}")
    nsize = sum(H[f][2] >= 0 for f in files)
    chk("overlap", ovl == 0, f"no overlapping byte ranges in {len(files)} files", f"{ovl} overlapping tensors")
    nfail = [r["name"] for r in rows if ISZ.get(r["dtype"], 0) * math.prod(r["dims"]) != r["nbytes"]]
    chk("nbytes", not nfail, "nbytes == prod(shape) × itemsize for all tensors",
        f"{len(nfail)} tensors with nbytes != prod(shape) × itemsize (e.g. {nfail[:1]})")
    chk("cover", not gaps and not tail and nsize == len(files),
        f"data regions fully covered, {nsize} files end at their last tensor (gaps 0)",
        f"{len(gaps)} gaps ({gap_b} B) · {len(tail)} files with tail bytes · {len(files) - nsize} file sizes unknown"
        f" — details in {summ_path}")
    tot = sum(r["nbytes"] for r in rows)
    chk("total", tot == total_meta == a.expect_total, f"total {tot} B == index total_size == {a.expect_total}",
        f"total {tot} B · index total_size {total_meta} · expected {a.expect_total}")
    chk("count", len(rows) == len(wmap) == a.expect_count, f"tensor count {len(rows)} == index == {a.expect_count}",
        f"tensor count {len(rows)} · index {len(wmap)} · expected {a.expect_count}")
    if unq:
        say(qlog.warn, "qfmt", f"{len(unq)} packed-dtype tensors outside quantized_layers (e.g. {unq[0]})")
    prefixes = set()
    for r in rows:
        p = r["name"].split(".")
        prefixes.update(".".join(p[:k]) for k in range(1, len(p)))
    unused = [m for m in qmods if m not in prefixes]
    chk("qmods", not unused, f"all {len(qmods)} quantized_layers modules have tensors",
        f"{len(unused)} quantized_layers entries without tensors: {' '.join(unused[:3])}")

    # each format's parts: dtypes and shapes against the weight
    by = {r["name"]: r for r in rows}
    ferr = []
    for r in rows:
        k, f, d = r["kind"], r["fmt"], r["dims"]
        if k not in ("weight", "scale", "scale_2", "input_scale"):
            continue
        pre = r["name"].rsplit(".", 1)[0]
        w = by.get(pre + ".weight")
        if w is None:
            ferr.append(f"{r['name']}: no weight")
            continue
        n, kk = w["dims"][0], w["dims"][1] * PACK.get(f, 1)
        want = {("weight", "nvfp4_csf"): ("U8", [n, kk // 2]), ("weight", "nvfp4_w4a16"): ("U8", [n, kk // 2]),
                ("weight", "mxfp8"): ("F8_E4M3", [n, kk]), ("weight", "fp8_pb"): ("F8_E4M3", [n, kk]),
                ("scale", "mxfp8"): ("U8", [n, kk // 32]), ("scale", "nvfp4_w4a16"): ("F8_E4M3", [n, kk // 16]),
                ("scale", "fp8_pb"): ("F32", [n // 128, 1, kk // 128, 1]),
                ("scale_2", "nvfp4_csf"): ("F32", []), ("scale_2", "nvfp4_w4a16"): ("F32", []),
                ("input_scale", "nvfp4_csf"): ("F32", [])}.get((k, f))
        if k == "weight" and f in ("bf16", "fp32"):
            continue
        if want is None or (r["dtype"], d) != want:
            ferr.append(f"{r['name']}: {r['dtype']} {d} as {k} of {f} (want {want})")
    chk("fmt", not ferr, "every quantized part has its format's dtype and shape (weight, scales, globals)",
        f"{len(ferr)} parts off their format: {ferr[:2]}")

    # csf_32x2_v1 planes: five components, the geometry of the weight's scale plane [N, K/16]
    cerr, nplane, nexc = [], 0, 0
    for r in rows:
        if r["kind"] != "csf_codes":
            continue
        pre = r["name"][: -len(".weight_scale.csf32_codes")]
        w = by[pre + ".weight"]["dims"]
        R, C = w[0], w[1] * 2 // 16
        nb, npg = csf_geometry(R, C)
        want = {"bases": ("U8", [R]), "codes": ("U8", [R * C // 2]), "page_bases": ("U32", [npg]),
                "offsets": ("U16", [nb + npg]), "exceptions": ("U16", None)}
        for c, (dt, sh) in want.items():
            t = by.get(f"{pre}.weight_scale.csf32_{c}")
            if t is None or t["dtype"] != dt or (sh is not None and t["dims"] != sh) or (sh is None and len(t["dims"]) != 1):
                cerr.append(f"{pre}.weight_scale.csf32_{c}: {t and (t['dtype'], t['dims'])} want {dt} {sh}")
        if R % 32:
            cerr.append(f"{pre}: {R} rows not whole 32-row blocks")
        nplane += 1
        nexc += by[f"{pre}.weight_scale.csf32_exceptions"]["dims"][0]
    ncsf = sum(r["kind"].startswith("csf_") for r in rows)
    chk("csf", not cerr and ncsf == 5 * nplane,
        f"{nplane} csf_32x2_v1 planes, 5 components each, geometry of their weights · {nexc:,} exception records "
        f"({nexc / max(nplane, 1):.0f} a plane)", f"{len(cerr)} csf components off: {cerr[:2]}")

    # layer kinds against config.json
    lerr = []
    have = defaultdict(set)
    for r in rows:
        if r["layer"] not in ("-1", "v"):
            have[int(r["layer"])].add(r["block"])
    nex = defaultdict(set)
    for r in rows:
        if r["expert"] >= 0:
            nex[int(r["layer"])].add(r["expert"])
    t = M.t
    for L in range(M.n + len(M.mtp)):
        b = {x.replace("mtp_", "") for x in have[L]}
        if L in M.mtp:
            want = {"layernorm", "dsa", "indexer", "router", "expert", "shared", "head"}
        else:
            att = {"linear_attention": {"kda"}, "deepseek_sparse_attention": {"dsa", "indexer"}}[M.attn[L]]
            want = {"layernorm", "mhc"} | att | ({"dense"} if M.mlp[L] == "dense" else {"router", "expert", "shared"})
        if b != want:
            lerr.append(f"layer {L}: blocks {sorted(b)} want {sorted(want)}")
        if "expert" in want and len(nex[L]) != t["n_routed_experts"]:
            lerr.append(f"layer {L}: {len(nex[L])} experts")
    kv = [L for L in range(M.n) if M.attn[L] == "linear_attention"]
    ds = [L for L in range(M.n) if M.attn[L] == "deepseek_sparse_attention"]
    la = t.get("linear_attn_config", {})
    if la and (kv != la.get("kda_layers") or ds != la.get("full_attn_layers")):
        lerr.append("layer_types disagree with linear_attn_config")
    H_, V = t["hidden_size"], t["vocab_size"]
    nh, hd, nq = t["num_attention_heads"], t["qk_nope_head_dim"] + t["qk_rope_head_dim"], la.get("num_heads", 0)
    shp = {"model.language_model.embed_tokens.weight": [V, H_], "lm_head.weight": [V, H_],
           f"model.language_model.layers.{kv[0]}.self_attn.q_proj.weight": [nq * la.get("head_dim", 0), H_],
           f"model.language_model.layers.{ds[0]}.self_attn.q_b_proj.weight": [nh * hd, t["q_lora_rank"]],
           f"model.language_model.layers.{ds[0]}.self_attn.kv_b_proj.weight": [nh * (t["qk_nope_head_dim"] +
                                                                                    t["v_head_dim"]), t["kv_lora_rank"]],
           f"model.language_model.layers.{ds[0]}.self_attn.indexer.wq_b.weight": [t["index_n_heads"] *
                                                                                  t["index_head_dim"], t["q_lora_rank"]],
           f"model.language_model.layers.{ds[0]}.mlp.experts.0.gate_proj.weight": [t["moe_intermediate_size"], H_ // 2],
           "model.language_model.layers.0.mlp.gate_proj.weight": [t["intermediate_size"], H_],
           "model.language_model.layers.0.hc_attn_fn": [(2 + t["hc_mult"]) * t["hc_mult"], t["hc_mult"] * H_]}
    for n, s in shp.items():
        if n not in by or by[n]["dims"] != s:
            lerr.append(f"{n}: {by.get(n, {}).get('dims')} want {s}")
    chk("layers", not lerr, f"{M.n} decoder layers ({len(kv)} KDA, {len(ds)} DSA; dense "
                            f"{[L for L in range(M.n) if M.mlp[L] == 'dense']}) + MTP {sorted(M.mtp)} as config.json; "
                            f"{t['n_routed_experts']} experts a MoE layer; key shapes match",
        f"{len(lerr)} layer / shape mismatches: {lerr[:3]}")

    # placement: the generic rule check (bytes a rank)
    G = check(rows)
    nskip = sum(r["tp"] == "skip" for r in rows)

    # ---- write TSV ----
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")
    say(qlog.ok, "table", f"{len(rows)} rows → {a.out}")

    # ---- summary: stored bytes by block and format ----
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["block"], r["fmt"] + ("" if r["kind"] in ("weight", "tensor") else "/" + r["kind"]))
        agg[k][0] += 1
        agg[k][1] += r["nbytes"]
    summ += ["", "stored (whole checkpoint):", f"{'block':<15}{'format/kind':<28}{'count':>9}{'GiB':>10}"]
    for (b, q), (n, s) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        summ.append(f"{b:<15}{q:<28}{n:>9}{s / GIB:>10.3f}")
    summ.append(f"{'total':<43}{len(rows):>9}{tot / GIB:>10.3f}")

    # ---- summary: GiB a rank by block ----
    blk_fmt = defaultdict(set)
    stored = defaultdict(int)
    for r in rows:
        blk_fmt[r["block"]].add(r["fmt"])
        stored[r["block"]] += r["nbytes"]
    summ += ["", "a rank (kept = resident after load: csf decoded to E4M3, staging freed; read = bytes from the files):",
             f"{'block':<15}{'formats':<32}{'stored':>9}{'kept r0':>9}{'kept r1':>9}{'read r0':>9}{'read r1':>9}  GiB"]
    order = sorted(G, key=lambda b: -G[b][0])
    for b in order:
        summ.append(f"{b:<15}{','.join(sorted(blk_fmt[b])):<32}{stored[b] / GIB:>9.3f}{G[b][0] / GIB:>9.3f}"
                    f"{G[b][1] / GIB:>9.3f}{READ[b][0] / GIB:>9.3f}{READ[b][1] / GIB:>9.3f}")
    kt = [sum(v[k] for v in G.values()) for k in (0, 1)]
    rt = [sum(v[k] for v in READ.values()) for k in (0, 1)]
    summ.append(f"{'total':<47}{tot / GIB:>9.3f}{kt[0] / GIB:>9.3f}{kt[1] / GIB:>9.3f}{rt[0] / GIB:>9.3f}"
                f"{rt[1] / GIB:>9.3f}")
    say(qlog.info, "rank", f"kept {kt[0] / GIB:.2f} / {kt[1] / GIB:.2f} GiB (rank 0 / 1) · read {rt[0] / GIB:.2f} / "
                           f"{rt[1] / GIB:.2f} GiB · {nskip} tensors skipped "
                           f"({sum(r['nbytes'] for r in rows if r['tp'] == 'skip') / GIB:.2f} GiB)")

    # ---- summary: one layer of each kind, a rank ----
    def layer_line(L, tag):
        per = defaultdict(lambda: [0, 0])
        for r in rows:
            if r["layer"] == str(L):
                g = check([r])
                for bb, v in g.items():
                    per[bb][0] += v[0]
                    per[bb][1] += 1
        s = sum(v[0] for v in per.values())
        say(qlog.info, "layer", f"{tag} layer {L}: {s / 2**20:.1f} MiB a rank (" + ", ".join(
            f"{bb} {v[0] / 2**20:.1f}" for bb, v in sorted(per.items(), key=lambda kv: -kv[1][0])) + ")")

    summ.append("")
    layer_line(0, "KDA + dense")
    layer_line(kv[1] if kv[1] > 2 else [x for x in kv if x > 2][0], "KDA + MoE")
    layer_line(ds[0], "DSA + MoE")
    for L in sorted(M.mtp):
        layer_line(L, "MTP")
    if gaps or tail:
        summ += ["", "coverage details:"] + gaps + tail
    with open(summ_path, "w") as fo:
        fo.write(f"# tensor_table summary · {a.ckpt} · {len(files)} shard files\n" + "\n".join(summ) + "\n")
    top = " · ".join(f"{b} {G[b][0] / GIB:.1f}" for b in order[:4])
    (qlog.ok if not bad else qlog.warn)(
        "table", f"{len(rows):,} tensors · {tot / 1e9:.2f} GB · checks {nchk[0] - len(bad)}/{nchk[0]} · a rank "
                 f"{kt[0] / GIB:.2f} / {kt[1] / GIB:.2f} GiB ({top}) · summary {summ_path}")
    if bad:
        qlog.fail("table", f"{len(bad)} checks failed: {' '.join(bad)}")


if __name__ == "__main__":
    main()
