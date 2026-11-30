#!/usr/bin/env python3
"""gate.py — the correctness gate (skeleton): the engine (TP=2, both ranks) against the reference forward
(tools/ref/<model>_ref.py dumps — MODEL: written from the official serving code; the drafter's round too when the model
drafts), layer by layer. Run through tools/tp2.sh (it appends --rank and --head-ip):
  G53_TREE=<t> tools/tp2.sh gate python3 engine/tests/gate.py [--ref /work/results/ref] [--names a,b]
Both ranks make the same calls; the rank that finds the dumps compares and writes <ref>/gate-<name>.txt (the other
needs only <ref>/prompts.json). Per prompt:
  A. one prefill step over the whole prompt: per-layer taps (MODEL: layer_lines — residual, attention / FFN outputs,
     the model's own pieces) and the final hidden at the dump's positions; logits there (top-1 agreement, KL, max |Δ|)
     and the prompt's next-token NLL, engine and reference side by side
  C. a draft round from the end of the prompt (bonus = the engine's argmax at the last row): drafts and their logit
     rows against the reference drafter's round at that row (when the model drafts and the dump has it)
  B. the same prompt through the caches: chunks of 1000, the rest less 32 as one chunk, then 32 decode steps — logits
     of the last 32 against the reference and against step A (batch invariance: bitwise; prefill vs decode may differ
     in the last bits when the engine's prefill rule allows it — then judged against the reference's noise floor)
  D. greedy draft rounds from the prompt's end against plain greedy decoding (the same 33 tokens), draft acceptance"""
import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import model as M  # noqa: E402
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/results/ref")
ap.add_argument("--names", default="ko_short,en_tools,doc_long")  # MODEL: tools/ref/prompts.py names
ap.add_argument("--model", default="/models/GLM-5.3-Flash-FP4-Local")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--max-rows", type=int, default=4608)
ap.add_argument("--exact-p", action="store_true", help="diagnostics: attention P exact (G53_EXACT_P=1), not bf16")
ap.add_argument("--tag", default="", help="suffix of the summary files")
a = ap.parse_args()
if a.exact_p:
    os.environ["G53_EXACT_P"] = "1"
LAYERS = 0  # MODEL: decoder layers (config.json)


def layer_lines(taps, D, sel):
    """MODEL: per-layer comparison lines of step A: taps = E.taps() (the engine binding's tuple, e.g. residual / attention
    / FFN outputs per layer, expert sets, the model's own pieces, final hidden), D = the reference dump. Return
    (lines, hidden) — hidden the engine's final hidden at sel (or None)."""
    return [f"MODEL: gate.py layer_lines not written ({LAYERS} layers)"], None


t0 = time.time()
prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
have = {n: os.path.exists(os.path.join(a.ref, f"{n}.safetensors")) for n in a.names.split(",")}
CMP = any(have.values())  # this rank compares


def say(*x):
    if CMP or a.rank == 0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s · compares: {CMP}")
E.init(a.model, a.table, a.rank, a.head_ip, 2, 8192, a.max_rows, 512, a.port)
for f in M.INIT_CALLS + (("draft_init",) if M.DRAFTS else ()):  # MODEL: server/model.py
    getattr(E, f)()
say(f"[gate] loaded · {time.time() - t0:.0f} s")


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def logit_stats(lg, ref):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (lg.argmax(-1) == ref.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg - ref).abs().max().item()


def nll_stats(lg, ref, nxt):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
    t = torch.tensor(nxt, device=lg.device)[:, None]
    conf = lp.max(-1).values.exp() >= 0.5
    agree = (lg.argmax(-1) == ref.argmax(-1))[conf].float()
    return (-lq.gather(1, t).mean().item(), -lp.gather(1, t).mean().item(),
            agree.mean().item() if conf.any() else float("nan"), int(conf.sum()))


def overlap(x, y):
    """mean over rows of |x ∩ y| / |y| (index lists, −1 = none)"""
    x, y = x.long(), y.long()
    n = x.shape[0]
    off = torch.arange(n, device=x.device)[:, None] << 32
    xv, yv = x >= 0, y >= 0
    hit = torch.isin((x + off)[xv], (y + off)[yv])
    per = torch.zeros(n, device=x.device).index_add_(0, xv.nonzero()[:, 0], hit.float())
    return (per / yv.sum(1).clamp_min(1)).mean().item()


def sets_equal(x, y):
    """rows whose sorted id sets are equal"""
    return (x.long().sort(-1).values == y.long().sort(-1).values).all(-1).float().mean().item()


for name in a.names.split(","):
    ids = prompts[name]
    T = len(ids)
    sel = sorted(set(range(0, T, 16)) | set(range(max(0, T - 32), T)))
    D = load_file(os.path.join(a.ref, f"{name}.safetensors"), device="cuda") if have[name] else None
    if D is not None:
        assert D["ids"].tolist() == ids and D["pos_sel"].tolist() == sel, f"{name}: dump ids / positions differ"
    lines = []
    # ---- A: one step
    E.reset(0)
    E.set_taps(sel)
    t = time.time()
    lgA = E.step(ids, list(range(T)), [0], [0, T], False, sel)
    torch.cuda.synchronize()
    dt = time.time() - t
    taps = E.taps()
    E.set_taps([])
    say(f"[gate] {name}: A {T} tokens in one step · {dt:.2f} s")
    if D is not None:
        lines.append(f"{name}: {T} tokens · prefill step {dt:.2f} s")
        ll, hid = layer_lines(taps, D, sel)
        lines += ll
        if hid is not None and "hidden" in D:
            lines.append(f"hidden: rel {rel(hid, D['hidden']):.2e}")
        top1, kl, klmax, dmax = logit_stats(lgA, D["logits_sel"])
        lines.append(f"logits at {len(sel)} positions: top-1 agree {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · "
                     f"max |Δ| {dmax:.3f}")
        k = [i for i, p in enumerate(sel) if p + 1 < T]
        ne, nr, ca, nc = nll_stats(lgA[k], D["logits_sel"][k], [ids[sel[i] + 1] for i in k])
        lines.append(f"prompt next-token NLL at {len(k)} positions: engine {ne:.3f} · reference {nr:.3f} · "
                     f"top-1 agree where the reference is sure {ca:.3f} ({nc} positions)")
    del taps
    # ---- C: a draft round from the end of the prompt (the slot's source = row T − 1 of step A)
    bonus = int(lgA[-1].argmax())
    if not M.DRAFTS:
        dr = []
    else:
        t = time.time()
        dr = E.draft_at(0, bonus, T)
        dl = E.draft_logits()
        torch.cuda.synchronize()
        dtc = time.time() - t
        say(f"[gate] {name}: C bonus {bonus} drafts {dr} · {dtc * 1e3:.1f} ms")
        fd = os.path.join(a.ref, f"{name}.draft.safetensors")
        if D is not None and os.path.exists(fd):
            F = load_file(fd, device="cuda")
            rows = F["rows"].tolist()
            if T - 1 in rows:
                j = rows.index(T - 1)
                rb, rd = int(F["bonus"][j]), F["drafts"][j].tolist()
                n = 0
                while n < min(len(dr), len(rd)) and dr[n] == rd[n]:
                    n += 1
                top1, kl, klmax, dmax = logit_stats(dl, F["logits"][j])
                lines.append(f"draft round at row {T - 1}: bonus engine {bonus} / ref {rb} · drafts {dr} vs ref {rd} "
                             f"(first {n} equal) · draft logits top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · "
                             f"max |Δ| {dmax:.3f}" + ("" if rb == bonus else " · (bonus differs: not comparable)"))
    # ---- B: through the caches
    E.reset(0)
    tail = min(32, T - 1)
    cut = T - tail
    pos = 0
    t = time.time()
    while pos < cut:
        n = min(1000, cut - pos)
        E.step(ids[pos:pos + n], list(range(pos, pos + n)), [0], [0, n], False)
        pos += n
    outs = [E.step([ids[p]], [p], [0], [0, 1], False)[0] for p in range(cut, T)]
    torch.cuda.synchronize()
    dtb = time.time() - t
    lgB = torch.stack(outs)
    idx = [sel.index(p) for p in range(cut, T)]
    same = (lgB - lgA[idx]).abs().max().item()
    bits = torch.equal(lgB.view(torch.int32), lgA[idx].view(torch.int32))
    say(f"[gate] {name}: B cached path {dtb:.1f} s · against step A max |Δ| {same:.3g} (bitwise {bits})")
    if D is not None:
        top1, kl, klmax, dmax = logit_stats(lgB, D["logits_sel"][idx])
        lines.append(f"cached path (chunks of 1000, then {tail} single steps, {dtb:.1f} s): top-1 agree {top1:.3f} · "
                     f"KL mean {kl:.2e} max {klmax:.2e} · max |Δ| {dmax:.3f} · against step A max |Δ| {same:.3g} "
                     f"(bitwise {bits})")
    # ---- D: greedy draft rounds against plain greedy decoding from the same prompt (tokens must be identical)
    if M.DRAFTS:
        N = 32
        plain, t = [], int(lgB[-1].argmax())
        for i in range(N):
            plain.append(t)
            t = int(E.step([t], [T + i], [0], [0, 1], False)[0].argmax())
        plain.append(t)
        E.reset(0)
        E.step(ids, list(range(T)), [0], [0, T], False)
        E.spec_stats(True)
        spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
        rounds = 0
        while len(spec) < N + 1:
            spec += E.spec_round([0], True, [])[0]
            rounds += 1
        st = E.spec_stats(True)
        same = spec[:N + 1] == plain
        say(f"[gate] {name}: D {rounds} draft rounds → {len(spec)} tokens · identical to plain greedy {same} · accepted "
            f"{st['accepted'] / max(1, st['verified']):.3f} of verified drafts · {st['emitted'] / max(1, st['rounds']):.2f} "
            f"tokens a round")
        if D is not None:
            lines.append(f"greedy draft rounds from the prompt end: {rounds} rounds, {len(spec)} tokens, identical to plain "
                         f"greedy decoding {same} · draft acceptance {st['accepted'] / max(1, st['verified']):.3f} · "
                         f"{st['emitted'] / max(1, st['rounds']):.2f} tokens a round")
    if D is not None:
        txt = "\n".join(lines)
        print(txt, flush=True)
        open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write(txt + "\n")
    del D
    torch.cuda.empty_cache()
E.close()
say(f"[gate] done · {time.time() - t0:.0f} s")
