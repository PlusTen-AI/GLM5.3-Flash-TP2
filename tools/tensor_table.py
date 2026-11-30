#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for the checkpoint. Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv>

Reads every *.safetensors header in the directory and writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer, -1 = model-global (MODEL: other groups, e.g. a draft head's layers)
  block   the model's tensor families (MODEL: classify() names them: embed, lm_head, attention, experts, …)
  tp      TP = 2 placement, read by engine/src/core/weights.cc (rules in weights.h):
            rep · own:k · d<k> (dim k halved) · heads:G:<n><r|s>,… · rng:a,b,c (dim0 row ranges) · skip
  lin     for a linear stored as several tensors (a quantized format's parts, FORMAT_PARTS): the linear's split —
          out (output features) | in (input features) | rep; '-' for plain tensors

MODEL: the TP = 2 plan of this checkpoint goes here (which tensors are replicated, split by heads / features / rows,
and why), with a pointer to docs/model.md. The generic parts below (header reading, the index check, the per-rank
byte count of every rule, the writer) stay as they are; classify(), format_tp() and rng_rule() are the model's.
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
# MODEL: the tensor-name suffixes of one linear of a multi-tensor weight format (e.g. a quantized format's packed
# weights + scales); empty = every tensor is plain
FORMAT_PARTS = ()


def classify(name):
    """MODEL: → (layer, block, part, rule) for one tensor name. rule: 'out' | 'in' | 'rep' for a FORMAT_PARTS
    linear's parts (format_tp turns it into each part's tp), or 'tp:<rule>' for a plain tensor's explicit rule
    (tp:rep, tp:d0, tp:heads:…, tp:rng, tp:own:0, tp:skip). Unknown names must fail (SystemExit), never default."""
    raise SystemExit(f"MODEL: tools/tensor_table.py classify() is not written yet (first tensor: {name})")


def format_tp(name, lin, shapes):
    """MODEL: tp of one FORMAT_PARTS part for a linear split `lin` (out | in | rep), with the format's checks (e.g. the
    half a multiple of the format's block)."""
    raise SystemExit(f"MODEL: tools/tensor_table.py format_tp() is not written yet ({name}, {lin})")


def rng_rule(r, by, ckpt):
    """MODEL: a 'tp:rng' tensor's row ranges 'rng:a,b,c' (rank 0 rows [a, b), rank 1 [b, c)), e.g. read from index
    tensors of the checkpoint (read_tensor)."""
    raise SystemExit(f"MODEL: tools/tensor_table.py rng_rule() is not written yet ({r['name']})")


def read_tensor(path, off, nbytes, fmt):
    with open(path, "rb") as fh:
        fh.seek(off)
        b = fh.read(nbytes)
    return list(struct.unpack("<" + fmt * (nbytes // struct.calcsize(fmt)), b))


def build(ckpt):
    rows = []
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        f = os.path.basename(path)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=8 + n + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    idx = os.path.join(ckpt, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        have = {r["name"]: r["file"] for r in rows}
        miss = [k for k, f in wm.items() if have.get(k) != f]
        if miss:
            raise SystemExit(f"{len(miss)} index entries not found in the shards, e.g. {miss[0]}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: r["dims"] for r in rows}
    by = {r["name"]: r for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = bool(FORMAT_PARTS) and r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule
        elif rule == "rep":
            r["tp"], r["lin"] = "rep", "-"  # plain tensors under a replicated block
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
        if r["tp"] == "rng":
            r["tp"] = rng_rule(r, by, ckpt)
    return rows


def check(rows):
    """gate 1: every tensor has one rule; the splits divide; the parts of a linear agree. → per-rank bytes by block.
    MODEL: add the checkpoint's own shape checks (layer kinds against config.json) at the end."""
    G = defaultdict(lambda: [0, 0])
    lin = defaultdict(set)
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
        isz = ISZ[r["dtype"]]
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
            G[r["block"]][rk] += b
        if r["nbytes"] != isz * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    return G


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    rows = build(ckpt)
    G = check(rows)
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")
    tot = [sum(v[k] for v in G.values()) for k in (0, 1)]
    n_skip = sum(r["tp"] == "skip" for r in rows)
    print(f"[table] {len(rows)} tensors ({n_skip} skipped) → {out} · per rank {tot[0] / 2**30:.2f} / "
          f"{tot[1] / 2**30:.2f} GiB: " + " · ".join(f"{k} {v[0] / 2**30:.2f}" + (f"/{v[1] / 2**30:.2f}" if v[0] != v[1] else "")
                                                   for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if v[0] or v[1]))


if __name__ == "__main__":
    main()
