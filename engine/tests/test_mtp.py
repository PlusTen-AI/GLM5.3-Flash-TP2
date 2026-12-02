#!/usr/bin/env python3
"""test_mtp.py — the MTP drafter (engine/src/model/mtp.{h,cc}, kernels/dhead) on the checkpoint's layer 45, its own
formats (shared MXFP8 head, kv_b MXFP8, experts W4A16).

  python3 engine/tests/test_mtp.py build   compile the binding only
  python3 engine/tests/test_mtp.py check   drafts == base: the reference prompt's 64 final-norm rows fed, then one
                                           draft round of 5 from the held row — both TP2 rank halves on one GPU
                                           (tests/bind/mtp_test.cpp pair mode, eager), greedy and T 1: the patch set
                                           G53_MTP_CHECK_SET (default: P3000–P752 on) against them all off — drafts,
                                           every step's logits, g and core/spec's q rows bitwise; the greedy drafts
                                           against the reference's too
  python3 engine/tests/test_mtp.py time    ms a draft round at B 1 and 4 for ndraft 5 and 2 (time() below)
The tensor table: <work>/dev/mtp/table.tsv (written by tools/tensor_table.py if missing).
"""
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.environ.get("G53_MODEL", "/models/GLM-5.3-Flash-FP4-Local")
REF = os.environ.get("G53_REF", "/work/dumps/ref")
TABLE = os.environ.get("G53_TABLE", "/work/dev/mtp/table.tsv" if os.path.isdir("/work/dev/mtp") else "/tmp/table.tsv")
SRC = ["src/model/mtp.cc", "src/model/patches.cc", "src/kernels/dhead/dhead.cu", "src/kernels/gemm/gemm.cu",
       "src/kernels/moe/moe.cu", "src/kernels/mla/mla.cu", "src/kernels/indexer/indexer.cu",
       "src/kernels/linear/linear.cu", "src/kernels/misc/misc.cu", "src/kernels/sample/sample.cu",
       "src/kernels/sample/penalty.cu", "src/kernels/comm/rdma_ar.cu", "src/core/cache.cc", "src/core/kv_pool.cc",
       "src/core/step.cc", "src/core/stage.cc", "src/core/spec.cc", "src/core/weights.cc", "src/core/comm.cc",
       "src/core/program.cc", "src/core/lanes.cc"]
HEAD_MX, HEAD_FP4 = 0, 1
ND = 5


def mod():
    log = "/work/dev/mtp/build.log" if os.path.isdir("/work/dev/mtp") else "/tmp/mtp-build.log"
    try:
        return ext.load("mtp_test", SRC, log=log, ldflags=ext.ENGINE_LDFLAGS)
    except Exception as x:  # noqa: BLE001
        print(f"[mtp] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
        sys.exit(1)


def table():
    if not os.path.exists(TABLE):
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/tensor_table.py"), MODEL, TABLE], check=True,
                       stdout=subprocess.DEVNULL)
    return TABLE


PATCHES = "mtp_pdl,mtp_l2pf,mtp_qs_side,mtp_graph_parts"


def apply(M, ps):
    for t in [x for x in ps.split(",") if x]:
        M.patch(t[1:], t[0] == "+")


def check():
    from safetensors.torch import load_file
    M = mod()
    meta = json.load(open(os.path.join(REF, "meta.json")))
    h = load_file(os.path.join(REF, "pass00.safetensors"), device="cuda")["final.norm"].to(torch.bfloat16).contiguous()
    ids, gen, want = meta["prompt_ids"], meta["generated_ids"], meta["mtp_drafts"]
    nxt = ids[1:] + [-1]  # the last row's token (gen[0]) is q.last: held until the draft
    M.setup(2, MODEL, table(), 2, 4096, HEAD_MX, ND, 128, 1024)
    ps = os.environ.get("G53_MTP_CHECK_SET", ",".join("+" + x for x in PATCHES.split(",")))
    base = ",".join("-" + x for x in PATCHES.split(","))
    out = {}
    for name, st in (("base", base), ("set", ps)):
        apply(M, st)
        out[name] = (M.ref_run(h, nxt, gen[0], 0.0, HEAD_MX, True, True, ND, 0),
                     M.ref_run(h, nxt, gen[0], 1.0, HEAD_MX, True, True, ND, 7))
    (g0, s0), (g1, s1) = out["base"], out["set"]
    eq = (g1["drafts"] == g0["drafts"] and s1["drafts"] == s0["drafts"] and
          all(bool(torch.equal(x[k], y[k])) for x, y in ((g1, g0), (s1, s0)) for k in ("logits", "g")) and
          bool(torch.equal(s1["qs"], s0["qs"])) and bool(torch.equal(s0["qs"], s0["logits"])))
    ranks = g0["drafts"][0] == g0["drafts"][1] and bool(g0["logits"].equal(g0["logits_r1"]))
    print(f"[mtp] greedy drafts {g0['drafts'][0]} · reference {want} · "
          f"{'IDENTICAL' if g0['drafts'][0] == want else 'DIFFER'} · ranks {'equal' if ranks else 'DIFFER'}", flush=True)
    print(f"[mtp] [{ps}] vs base (pair, eager; greedy + T 1): drafts, logits, g, q rows "
          f"{'BITWISE' if eq else 'DIFFER'}", flush=True)
    M.close()
    bad = (g0["drafts"][0] != want) + (not ranks) + (not eq)
    print(f"[mtp] check {'OK' if not bad else 'FAILED'}")
    return bad


def time():
    """ms a draft round (draft() wall: inputs up, graph replay, drafts down) of rank 0's half — each collective held for
    tools/floor.py's cost (8 µs + bytes / 20 GB/s) with no DRAM traffic, as the RDMA transport leaves the GPU — at B 1
    and 4 (3 step-0 rows a sequence, context 8192), serving sampling (generation_config: T 1.0, top_p 0.95), ndraft 5
    and 2. Patch sets G53_MTP_SETS ("+a,-b;…", each applied on top of the previous; default: base, then P3000 … P752
    added one at a time) side by side in the process: 2 warm-up rounds (eager, capture), 8 timed (replays); every set's
    last round (drafts, draft logits) bitwise against the first set's."""
    from safetensors.torch import load_file
    M = mod()
    meta = json.load(open(os.path.join(REF, "meta.json")))
    h = load_file(os.path.join(REF, "pass00.safetensors"), device="cuda")["final.norm"].to(torch.bfloat16).contiguous()
    toks = meta["prompt_ids"]
    dflt = [",".join("-" + x for x in PATCHES.split(","))] + ["+" + x for x in PATCHES.split(",")]
    sets = os.environ["G53_MTP_SETS"].split(";") if os.environ.get("G53_MTP_SETS") else dflt
    for nd in (5, 2):
        M.setup(1, MODEL, table(), 4, 16384, HEAD_MX, nd, 128, 1024)
        for B in (1, 4):
            for ps in sets:
                apply(M, ps)
                M.time_run(h, toks, B, 3, 8192, 2, 1.0, 0.95, HEAD_MX, True, True, False)  # eager, capture
                r = M.time_run(h, toks, B, 3, 8192, 8, 1.0, 0.95, HEAD_MX, True, True, False)
                v = sorted(r["ms"])
                same = ""
                if ps == sets[0]:
                    ref = r
                else:
                    eq = r["drafts"] == ref["drafts"] and bool(torch.equal(r["logits"], ref["logits"]))
                    same = f" · last round vs [{sets[0]}] {'BITWISE' if eq else 'DIFFER'}"
                print(f"[mtp] draft round ndraft {nd} · B {B} · [{ps}]: {v[len(v) // 2]:.3f} ms (median of {len(v)}, "
                      f"min {v[0]:.3f}){same}", flush=True)
        M.close()


if __name__ == "__main__":
    what = sys.argv[1:] or ["check", "time"]
    if "build" in what:
        mod()
        print("[mtp] build OK")
        sys.exit(0)
    rc = 0
    if "check" in what:
        rc |= check()
    if "time" in what:
        time()
    sys.exit(rc)
