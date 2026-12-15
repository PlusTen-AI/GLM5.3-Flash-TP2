#!/usr/bin/env python3
"""gate.py — the correctness gate of GLM-5.3-Flash: the engine (TP=2, both ranks) against the reference forward
(tools/ref/glm53f_ref.py: the official glm5next math in the checkpoint's formats, TP2 rounding emulated) dumps at
<work>/dumps/ref — a 64-token chat prompt (pass00, one prefill step, positions 0–63) and 8 greedy decode steps (pass01 …
pass08, one row each at positions 64–71, fed the reference's own tokens). Run through tools/tp2.sh (it appends --rank
and --head-ip):
  G53_TREE=<t> tools/tp2.sh gate python3 engine/tests/gate.py [--ref /work/dumps/ref]
Rank 0 compares and prints (both ranks make the same calls). Per pass:
  · layer by layer (pass00 and pass01: every layer; the others: logits only): the residual streams entering each
    sublayer, the mHC post / comb coefficients, the sublayer inputs and outputs (after the all-reduce), the routed
    expert sets (rows whose top-8 set equals the reference's) — relative L2 error and max |Δ|
  · the final hidden (final-norm output), the logits (top-1 agreement, KL(ref ‖ engine), max |Δ|)
  · the greedy token of the pass against the reference's generated token (9 tokens: pass00's last row + 8 decodes)
The engine runs its own step kinds (prefill chunk for pass00, decode for the rest: mHC mixes from bf16 R' / the fp32
post sum as the reference does by kind). The formats' activation quantization (NVFP4 W4A4 experts, MXFP8 / FP8-block
W8A8) and the engine's own accumulation orders make the bits differ; the gate's numbers are judged against that noise
(errors grow slowly through the 45 layers, logits agree on top-1, the tokens are the reference's)."""
import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import ext  # noqa: E402
import iface  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/dumps/ref")
ap.add_argument("--model", default="/models/GLM-5.3-Flash-FP4-Local")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--out", default="/work/results/gate")
ap.add_argument("--layers-passes", default="0,1", help="passes compared layer by layer")
a = ap.parse_args()
R0 = a.rank == 0
LAYERS = 45


def say(*x):
    if R0:
        print(*x, flush=True)


t0 = time.time()
meta = json.load(open(os.path.join(a.ref, "meta.json")))
ids, gen = meta["prompt_ids"], meta["generated_ids"]
T, NP = len(ids), len(meta["passes"])
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s")
E.init(iface.cfg(a.model, a.table, a.rank, 2, a.head_ip, a.port, 1, 4096, 256, 64))  # (the target alone: no drafter)
say(f"[gate] loaded · {time.time() - t0:.0f} s")
# the dump's expert form of the decode passes must be the engine's (P4004 moe_dec_a16: W4A16 decode rows); a dump
# without the key is W4A4 (glm53f_ref.py before experts_decode was recorded)
want = "a16" if E.patch_on("moe_dec_a16") else "a4"
have = meta.get("experts_decode", "a4")
if have != want:
    E.close()
    raise SystemExit(f"[gate] the dump's decode experts are {have}, the engine's {want} (P4004 moe_dec_a16 "
                     f"{'on' if want == 'a16' else 'off'}): dump with glm53f_ref.py --experts-decode {want}, or run "
                     f"with G53_PATCHES={'-' if want == 'a16' else '+'}moe_dec_a16")
say(f"[gate] decode experts {want}: dump and engine alike")


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item(), (x - y).abs().max().item()


def logit_stats(lg, ref):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (lg.argmax(-1) == ref.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg - ref).abs().max().item()


SIDES = ("attn", "ffn")
lines, summary = [], {"passes": [], "experts_decode": want}
tp0 = lg0 = None  # pass 0's taps (when it is compared layer by layer) and logits: the noise reference below
E.reset(0)
toks = []
for p in range(NP):
    D = load_file(os.path.join(a.ref, meta["passes"][p]), device="cuda")
    if p == 0:
        step_ids, step_pos = ids, list(range(T))
    else:
        step_ids, step_pos = [gen[p - 1]], [T + p - 1]
    assert D["tokens"].tolist() == step_ids and D["positions"].tolist() == step_pos, f"pass {p}: dump tokens differ"
    layered = str(p) in a.layers_passes.split(",")
    E.set_taps(layered)
    t = time.time()
    lg = E.step(iface.PROMPT if p == 0 else iface.DECODE, step_ids, step_pos, [0], [0, len(step_ids)], True, [])
    torch.cuda.synchronize()
    dt = time.time() - t
    tk = int(lg[-1].argmax())
    toks.append(tk)
    rec = {"pass": p, "rows": len(step_ids), "token": tk, "ref_token": gen[p]}
    if R0:
        ln = [f"pass {p:02d} ({len(step_ids)} rows, {'prefill' if p == 0 else 'decode'}, {dt * 1e3:.0f} ms): token "
              f"{tk} vs reference {gen[p]} {'same' if tk == gen[p] else 'DIFFERENT'}"]
        if p == 0:
            lg0 = lg.clone()
        if layered:
            tp = E.taps()
            if p == 0:
                tp0 = {k: v[-1].clone() for k, v in tp.items()}  # the last prompt row (the noise reference below)
            if "embed" in tp:
                r, m = rel(tp["embed"], D["embed"])
                ln.append(f"  embed            rel {r:.2e}  max {m:.3g}")
            worst = {}
            for L in range(LAYERS):
                parts = []
                for sd in SIDES:
                    for k in ("res", "in", "out", "post", "comb"):
                        key = f"L{L}.{sd}.{k}"
                        if key in tp and key in D:
                            r, m = rel(tp[key], D[key])
                            parts.append(f"{sd}.{k} {r:.1e}")
                            worst[f"{sd}.{k}"] = max(worst.get(f"{sd}.{k}", 0.0), r)
                            rec.setdefault("layers", {}).setdefault(str(L), {})[f"{sd}.{k}"] = r
                key = f"L{L}.moe.ids"
                if key in tp and key in D:
                    same = (tp[key].long().sort(-1).values == D[key].long().sort(-1).values).all(-1).float().mean()
                    parts.append(f"experts {same.item():.3f}")
                    rec["layers"][str(L)]["experts"] = same.item()
                key = f"L{L}.idx.cnt"
                if key in tp and f"L{L}.idx.nsel" in D:
                    ok = torch.equal(tp[key].flatten().long(), D[f"L{L}.idx.nsel"].long())
                    parts.append(f"list sizes {'=' if ok else '≠'}")
                ln.append(f"  L{L:02d} " + " · ".join(parts))
            if "final.norm" in tp:
                r, m = rel(tp["final.norm"], D["final.norm"])
                ln.append(f"  final norm       rel {r:.2e}  max {m:.3g}")
                rec["final.norm"] = r
            ln.append("  worst over layers: " + " · ".join(f"{k} {v:.2e}" for k, v in worst.items()))
            del tp
        top1, kl, klmax, dmax = logit_stats(lg, D["logits"])
        ln.append(f"  logits: top-1 agree {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · max |Δ| {dmax:.3f}")
        rec.update(top1=top1, kl=kl, kl_max=klmax, dmax=dmax)
        print("\n".join(ln), flush=True)
        lines += ln
    summary["passes"].append(rec)
    E.set_taps(False)
    del D
    torch.cuda.empty_cache()
# ---- the noise reference: the prompt again through 64 decode-kind steps (recurrent KDA, fp32 mHC mix, kDec MoE / MLA /
# GEMM chains) — two valid executions of the same model by the engine's own kernels; their spread is the scale the
# reference comparison above is judged against
E.reset(0)
lgD = []
for t in range(T):
    E.set_taps(t == T - 1)
    lgD.append(E.step(iface.DECODE, [ids[t]], [t], [0], [0, 1], True, [])[0].clone())
lgD = torch.stack(lgD)
if R0:
    D = load_file(os.path.join(a.ref, meta["passes"][0]), device="cuda")
    tpD = E.taps()
    ln = [f"noise reference — the prompt through {T} decode steps (engine decode) vs the prefill step (engine prefill), "
          f"both vs the reference prefill; last prompt row per layer, rel L2" +
          (":" if tp0 is not None else ": (pass 0 not compared layer by layer — --layers-passes: logits only)")]
    for L in range(LAYERS if tp0 is not None else 0):
        parts = []
        for sd in SIDES:
            for k in ("in", "out"):
                key = f"L{L}.{sd}.{k}"
                if key in tpD and key in tp0:
                    rd, _ = rel(tpD[key][0], tp0[key])
                    rr, _ = rel(tp0[key], D[key][-1])
                    parts.append(f"{sd}.{k} dec/pf {rd:.1e} pf/ref {rr:.1e}")
        ln.append(f"  L{L:02d} " + " · ".join(parts))
    for nm, x, y in (("engine prefill vs reference", lg0, D["logits"]), ("engine decode vs reference", lgD, D["logits"]),
                     ("engine decode vs engine prefill", lgD, lg0)):
        top1, kl, klmax, dmax = logit_stats(x, y)
        ln.append(f"  logits of the {T} prompt rows, {nm}: top-1 agree {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · "
                  f"max |Δ| {dmax:.3f}")
        summary.setdefault("noise", {})[nm] = dict(top1=top1, kl=kl, kl_max=klmax)
    print("\n".join(ln), flush=True)
    lines += ln
    del D, tpD
E.set_taps(False)
same = toks == gen[:NP]
say(f"[gate] greedy tokens {toks} · reference {gen[:NP]} · {'IDENTICAL' if same else 'DIFFERENT'}")
lines.append(f"greedy tokens {toks} vs reference {gen[:NP]}: {'identical' if same else 'DIFFERENT'}")
summary["tokens_same"] = same
if R0:
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "gate.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
E.close()
say(f"[gate] done · {time.time() - t0:.0f} s")
