#!/usr/bin/env python3
"""test_mtp.py — the MTP drafter (engine/src/model/mtp.{h,cc}, kernels/dhead) on the checkpoint's layer 45.

  python3 engine/tests/test_mtp.py build   compile the binding only
  python3 engine/tests/test_mtp.py check   the reference's chain (tools/ref/glm53f_ref.py dumps, <work>/dumps/ref):
                                           step 0 over the 64 prompt rows (pass 0's final-norm hidden, next tokens =
                                           the prompt shifted + the first generated token), 4 chained drafts — both TP2
                                           rank halves on one GPU (tests/bind/mtp_test.cpp pair mode). Drafts == the
                                           reference's, per step the logits / g / u vs its dumps; the same with the
                                           NVFP4 draft head (tokens reported, not required)
  python3 engine/tests/test_mtp.py time    one rank's half (rank 0, collectives free): a draft round (step 0 over 3
                                           kept rows a sequence + 4 chained drafts, as graphs) at B 1 and B 4, context
                                           8192, greedy — draft head MXFP8 (the target's) vs NVFP4 copy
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


def rel(a, b):
    """‖a − b‖ / ‖b‖ and max |a − b| / max |b|"""
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp(min=1e-30)), float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def head_w():
    """the whole lm_head as exact bf16 (MXFP8 dequant) — the torch form of the target's head"""
    from safetensors import safe_open
    sys.path.insert(0, os.path.join(ROOT, "tools/ref"))
    from glm53f_load import mxfp8_bf16
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    t = {}
    for n in ("lm_head.weight", "lm_head.weight_scale"):
        with safe_open(os.path.join(MODEL, idx[n]), "pt", device="cuda") as f:
            t[n] = f.get_tensor(n)
    return mxfp8_bf16(t["lm_head.weight"], t["lm_head.weight_scale"])


def head_torch(W, g):
    """W8A8 MXFP8 logits of one row g (the reference's Linear 'mx' form, fp32 product)"""
    sys.path.insert(0, os.path.join(ROOT, "tools/ref"))
    from glm53f_load import mxfp8_act
    x = mxfp8_act(g.view(1, -1).to(torch.bfloat16)).float()
    return (x @ W.float().t()).view(-1) if W.numel() < 2**31 else torch.cat(
        [(x @ W[i:i + 32768].float().t()).view(-1) for i in range(0, W.shape[0], 32768)])


def check():
    from safetensors.torch import load_file
    M = mod()
    meta = json.load(open(os.path.join(REF, "meta.json")))
    p0 = load_file(os.path.join(REF, "pass00.safetensors"), device="cuda")
    D = load_file(os.path.join(REF, "mtp.safetensors"), device="cuda")
    ids, gen, want = meta["prompt_ids"], meta["generated_ids"], meta["mtp_drafts"]
    h = p0["final.norm"].to(torch.bfloat16).contiguous()
    n = h.shape[0]
    nxt = ids[1:] + [-1]                       # the last row's token (gen[0]) is q.last: held until the draft
    M.setup(2, MODEL, table(), 2, 4096, HEAD_FP4, ND, 128, 1024)
    Wh = head_w()
    bad = 0
    for head, name in ((HEAD_MX, "MXFP8 head (the target's)"), (HEAD_FP4, "NVFP4 draft head")):
        # kv_b FP8 direct (default) — the bf16-copy path (kernels/mla) once with the MXFP8 head as a cross-check
        if head == HEAD_MX:
            # step 0 alone: its attention / MoE outputs and routed experts against the reference's
            r0 = M.ref_run(h, nxt, gen[0], 0.0, head, True, True, 1, 0)
            ri = D["step0.L45.moe.ids"][-1].long().tolist()
            parts = " · ".join(f"{n} {rel(r0[n], D[f'step0.mtp.{n}'][-1])[0]:.1e}" for n in ("attn", "r", "moe"))
            print(f"[mtp] step 0 parts, rel ‖Δ‖ vs reference: {parts} · g {rel(r0['g'][0], D['step0.mtp.g'][-1])[0]:.1e} · "
                  f"routed experts {sorted(r0['ids'].tolist())} vs {sorted(ri)} "
                  f"({'same' if sorted(r0['ids'].tolist()) == sorted(ri) else 'DIFFER'})", flush=True)
            rb = M.ref_run(h, nxt, gen[0], 0.0, head, False, False, ND, 0)
            print(f"[mtp] kv_b bf16 copy (kernels/mla), eh_proj replicated: drafts {rb['drafts'][0]} · "
                  f"{'IDENTICAL' if rb['drafts'][0] == want else 'DIFFER'}", flush=True)
            bad += rb["drafts"][0] != want
        r = M.ref_run(h, nxt, gen[0], 0.0, head, True, True, ND, 0)
        same_ranks = r["drafts"][0] == r["drafts"][1] and bool(r["logits"].equal(r["logits_r1"]))
        ok = r["drafts"][0] == want and same_ranks
        if head == HEAD_MX:
            bad += not ok
        print(f"[mtp] {name}: drafts {r['drafts'][0]} · reference {want} · greedy {gen[1:1 + ND]} · "
              f"{'IDENTICAL' if r['drafts'][0] == want else 'DIFFER'} · ranks {'equal' if same_ranks else 'DIFFER'} · "
              f"eager {r['ms'][0]:.1f} ms", flush=True)
        cnt = int(r["cnt"][0])
        sl = r["list"][:cnt].long()
        ref_sl = D["share_tokens"].long()
        if head == HEAD_MX:
            print(f"[mtp]   shared list: {cnt} tokens · {'== reference' if sl.equal(ref_sl) else 'DIFFERS from reference'}")
        for k in range(ND):
            rl = D[f"step{k}.mtp.logits"][-1].float()
            ml = r["logits"][k]
            top = torch.topk(rl, 2).values
            g_r, g_m = rel(r["g"][k], D[f"step{k}.mtp.g"][-1])
            u_r, u_m = rel(r["u"][k], D[f"step{k}.mtp.u"][-1])
            l_r, l_m = rel(ml, rl)
            line = (f"[mtp]   step {k}: argmax {int(ml.argmax())} / ref {int(rl.argmax())} (ref top-2 margin "
                    f"{float(top[0] - top[1]):.3f}) · rel ‖Δ‖ (max |Δ| / max): u {u_r:.1e} ({u_m:.1e}) · g {g_r:.1e} "
                    f"({g_m:.1e}) · logits {l_r:.1e} ({l_m:.1e}, max |Δ| {float((ml - rl).abs().max()):.3f})")
            if head == HEAD_MX:  # the head alone: torch W8A8 on this g vs the kernel, and on the reference's g
                tl = head_torch(Wh, r["g"][k])
                tr = head_torch(Wh, D[f"step{k}.mtp.g"][-1])
                line += (f" · head(g) kernel vs torch {rel(ml, tl)[0]:.1e} · torch(ref g) vs ref "
                         f"{rel(tr.to(torch.bfloat16).float(), rl)[0]:.1e}")
            print(line, flush=True)
    del Wh
    M.close()
    print(f"[mtp] check {'OK' if not bad else 'FAILED'}")
    return bad


def time():
    M = mod()
    M.setup(1, MODEL, table(), 4, 16384, HEAD_FP4, ND, 128, 1024)
    for B in (1, 4):
        for head, kv8, ehs, tag in ((HEAD_MX, True, True, "head mxfp8 · kv_b fp8 · eh split"),
                                    (HEAD_FP4, False, True, "head nvfp4 · kv_b bf16 · eh split"),
                                    (HEAD_FP4, True, False, "head nvfp4 · kv_b fp8 · eh replicated"),
                                    (HEAD_FP4, True, True, "head nvfp4 · kv_b fp8 · eh split (default)")):
            ms = M.time_run(B, 3, 8192, 24, 0.0, head, kv8, ehs, False)["ms"]
            v = sorted(ms[4:])
            print(f"[mtp] draft round (5 drafts, step 0 over 3 rows a sequence, ctx 8192) B {B} · {tag}: "
                  f"{v[len(v) // 2]:.3f} ms (median of {len(v)})", flush=True)
    pr = M.time_run(1, 3, 8192, 6, 0.0, HEAD_FP4, True, True, True)["prof"]
    print("[mtp] stages (sync mode 2, B 1, default; ms a round, synchronized eager — launch gaps included):")
    for what, line, ms in pr:
        print(f"[mtp]   {what:18s} {ms:7.3f}")
    print(f"[mtp]   total {sum(x[2] for x in pr):.3f}")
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
