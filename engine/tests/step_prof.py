#!/usr/bin/env python3
"""step_prof.py — where a verify step's time goes (TP=2; through tools/tp2.sh, which appends --rank and --head-ip):
  G53_TREE=<t> tools/tp2.sh prof python3 engine/tests/step_prof.py [--ctx 8192] [--rows 1,2,4,6] [--reps 8]
One sequence prefilled to --ctx (doc_long's tokens repeated), then for each verify width n in --rows: an n-row step
(all logits, rewound to the same position each time — a draft round's verify step), and one drafting (draft_at, when
the model drafts: server/model.py DRAFTS > 0) at the end of the prompt:
  wall    median ms of --reps calls (synchronized at each end, nothing in between)
  parts   the same with every stage synchronized and timed (the step assembly's chk points, sync mode 2): ms per call
          of each stage. Synchronizing every stage adds ~tens of µs a stage, so the parts sum above the wall time.
Also each node's MemFree after load and after each of the model's init calls (memory). Rank 0 prints.

--pf 0,131072 (MODEL: GLM's prefill points): before the verify widths, one --chunk-row prompt chunk (default 8192 with
--pf) at each position (the slot prefilled to it first): wall lanes + SP (P260 / P261) and eager, the eager parts by op;
--pf-ab: patch groups off / on there (walls, and a bitwise check of a fresh chunk at 0). --no-mtp: no drafter.
--slots / --ctx-max / --pool: the serving shape (e.g. 4 slots, 1M) and its KV pool right after init (its line).

--seqs 1,4,8,16 (concurrency, conc_prof.py — MODEL: the model's own concurrency profile, not in base): max(seqs) slots,
each prefilled to --ctx, then draft rounds over the first B slots for each B (rounds, phases, parts).
MODEL: the per-token cache bytes of the pool line come from server/model.py TOKEN_BYTES."""
import argparse
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import model as M  # noqa: E402
import ext  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--rows", default="1,2,4,6")
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--model", default="/models/GLM-5.3-Flash-FP4-Local")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--reserve", type=float, default=15.0)
ap.add_argument("--ab", default="", help="patch groups 'a,b;c;+d,e' (a group's names switched together, '+name' on in "
                "both arms): first, per group, wall ms of each --rows width with it off / on in two alternating rounds "
                "(A B A B), and whether the off and on logits are bitwise equal")
ap.add_argument("--seqs", default="", help="concurrency profile: B values (e.g. 1,4,8,16); the other modes are skipped")
ap.add_argument("--variants", default="base=", help="--seqs: 'name=+patch,-patch;…' (each on top of the defaults)")
ap.add_argument("--conc-ab", action="store_true", help="--seqs: A/B walls only (drafting variants, fixed-shape "
                "verify-kind steps P530 off / on, a mixed-shape verify sequence P531 off / on) instead of the rounds")
ap.add_argument("--staged-variant", default="", help="--seqs: also the staged parts under this variant at the largest B")
ap.add_argument("--ab-env", default="", help="VAR=v1/v2/…: the 'on' runs once per value of VAR")
ap.add_argument("--pf", default="", help="prefill points: positions of one --chunk-row chunk each (e.g. 0,131072)")
ap.add_argument("--chunk", type=int, default=0, help="prefill chunk rows (default 4096; 8192 with --pf)")
ap.add_argument("--pf-ab", default="", help="--pf: a patch group (as --ab) off / on: walls of each point in two "
                "alternating rounds, and a 64-row logits bitwise check of a fresh chunk at position 0 (reset slot)")
ap.add_argument("--slots", type=int, default=1)
ap.add_argument("--ctx-max", type=int, default=0, help="positions a slot holds (default: what the points need)")
ap.add_argument("--pool", type=float, default=-1.0, help="right after init: the KV pool (P125 kv_pool_init) with this "
                "many GiB kept free, its line (the measurements then run in it)")
ap.add_argument("--no-mtp", action="store_true", help="no drafter (no drafting line)")
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


ROWS = [int(x) for x in a.rows.split(",")]
if a.seqs:
    try:
        import conc_prof  # noqa: E402  (MODEL: engine/tests/conc_prof.py, the model's concurrency profile)
    except ImportError:
        raise SystemExit("--seqs needs engine/tests/conc_prof.py (MODEL: not in base)") from None
    conc_prof.main(a, say)
    sys.exit(0)
PF = [int(x) for x in a.pf.split(",")] if a.pf else []
CH = a.chunk or (8192 if PF else 4096)
DRAFTS = 0 if a.no_mtp else M.DRAFTS
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
CTX = max([a.ctx_max] + [a.ctx] + [p + CH for p in PF]) + 64
E.init(a.model, a.table, a.rank, a.head_ip, a.slots, CTX, CH, 64, a.port, False, not a.no_mtp)
mf = [("load", E.mem_free())]
for f in M.INIT_CALLS + (("draft_init",) if DRAFTS else ()):  # MODEL: server/model.py
    getattr(E, f)()
    mf.append((f, E.mem_free()))
say("[mem] MemFree GiB rank0/rank1 · " + " · ".join(f"after {k} {v[0]:.1f}/{v[1]:.1f}" for k, v in mf))
if a.pool >= 0:  # the server's pool (P125): min MemFree (+ its pool) of both nodes − the reserve
    tot = E.kv_pool_init(a.pool, 0.0, True)
    say(f"[mem] {a.slots} slots × {CTX} positions, KV pool with {a.pool} GiB kept free: {tot} chunks = "
        f"{tot * 2 / 1024:.2f} GiB a rank ≈ {tot * 2 ** 21 / (M.TOKEN_BYTES or 1.0) / 1e6:.2f}M tokens")


def groups(spec):  # 'a,b;+c,d' → [(label, switched names, context names)]
    out = []
    for g in [x for x in spec.split(";") if x]:
        nm = [x for x in g.split(",") if x]
        out.append((g, [x for x in nm if not x.startswith("+")], [x[1:] for x in nm if x.startswith("+")]))
    return out


def arm(grp, on):
    _, sw, ctx = grp
    for p in ctx:
        E.patch(p, True)
    for p in sw:
        E.patch(p, on)


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int32), y.view(torch.int32))
# MODEL: GLM's runs have no prompts.json — the reference dump's prompt ids, repeated (the session-1 profile's tokens)
d = json.load(open(a.prompts))["doc_long"] if os.path.exists(a.prompts) else \
    json.load(open("/work/dumps/ref/meta.json"))["prompt_ids"]
ids = (d * (CTX // len(d) + 2))[:CTX]


def timed(f, n):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        E.sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def staged(f, n):
    E.sync_mode(2)
    E.prof()
    for _ in range(n):
        f()
    E.sync()
    pr = E.prof()
    E.sync_mode(0)
    g = collections.OrderedDict()
    for what, line, ms, cnt in sorted(pr, key=lambda x: x[1]):
        g[what] = g.get(what, 0.0) + ms / n
    return g


def fill_to(p1, p0=0):
    for c0 in range(p0, p1, CH):
        n = min(CH, p1 - c0)
        E.fill(ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n])


if PF:  # MODEL: the prefill points (one chunk at each position: wall lanes + SP and eager, eager parts by op)
    pfgs = groups(a.pf_ab)
    dflt = {p: E.patch_on(p) for g in groups(a.pf_ab + ";" + a.ab) for p in g[1] + g[2]}
    for pfg in pfgs:  # bitwise: a fresh 8192-row chunk at position 0, the group off vs on (lanes + SP)
        sel = list(range(0, CH, CH // 64))[:64]
        lg = {}
        for on in (False, True):
            arm(pfg, on)
            E.reset(0)
            lg[on] = E.step(ids[:CH], list(range(CH)), [0], [0, CH], False, sel, 1).cpu()
        for p, v in dflt.items():
            E.patch(p, v)
        say(f"[chk] prefill {CH} @ 0, {pfg[0]} off vs on: {len(sel)} logit rows "
            f"{'BITWISE IDENTICAL' if same(lg[False], lg[True]) else 'DIFFERENT'}")
    E.reset(0)
    at = 0
    for p0 in sorted(PF):
        E.set_history(0, at)
        fill_to(p0, at)

        def chunk(p0=p0):
            E.set_history(0, p0)
            E.step(ids[p0:p0 + CH], list(range(p0, p0 + CH)), [0], [0, CH], False, [], 1)
        chunk()  # warm
        for pfg in pfgs:
            res = collections.OrderedDict()
            for _ in range(2):
                for on in (False, True):
                    arm(pfg, on)
                    res.setdefault("on" if on else "off", []).append(timed(chunk, 1))
            for p, v in dflt.items():
                E.patch(p, v)
            say(f"[ab] prefill {CH} @ {p0} lanes+SP, {pfg[0]} " + " · ".join(
                f"{k} {statistics.median(x):.1f} ({'/'.join(f'{y:.1f}' for y in x)})" for k, x in res.items()) + " ms")
        w_l = timed(chunk, 2)
        say(f"[info] {E.info(False)}")
        E.patch("pf_lanes", False)
        w_e = timed(chunk, 1)
        g = staged(chunk, 1)
        E.patch("pf_lanes", True)
        say(f"[prof] prefill {CH} rows @ {p0}: wall lanes+SP {w_l:.1f} ms ({CH / w_l * 1e3:.0f} tok/s) · eager "
            f"{w_e:.1f} ms · parts (synchronized, sum {sum(g.values()):.1f}): " +
            " · ".join(f"{k} {v:.3f}" for k, v in g.items()))
        at = p0 + CH
    E.set_history(0, min(a.ctx, at))  # (ms only: the rows below a.ctx are the prompt's; the KDA state is not rewound)
    if at < a.ctx:
        fill_to(a.ctx, at)
else:
    E.reset(0)
    fill_to(a.ctx)
m3 = E.mem_free()
say(f"[mem] after a {a.ctx}-token prefill {m3[0]:.1f}/{m3[1]:.1f} GiB")
P = a.ctx
lg = E.step([ids[P]], [P], [0], [0, 1], False)  # the source row for the drafting (position P)
bonus = int(lg[0].argmax())
P += 1


def verify(n):
    def f():
        E.set_history(0, P)
        E.step(ids[P:P + n], list(range(P, P + n)), [0], [0, n], True)
    return f


def draft():
    E.set_history(0, P)  # (the source: the step at P − 1 above; draft_at only writes rows ≥ P)
    E.draft_at(0, bonus, P)


E.set_history(0, P)
E.step(ids[P:P + 1], [P], [0], [0, 1], True)  # warm
def verify_lg(n):
    E.set_history(0, P)
    return E.step(ids[P:P + n], list(range(P, P + n)), [0], [0, n], True).cpu()


for grp in groups(a.ab):  # --ab: each group off vs on (each value of --ab-env), walls + a bitwise check
    var, vals = a.ab_env.split("=", 1) if a.ab_env else ("", "")
    vals = vals.split("/") if var else [""]
    was = {p: E.patch_on(p) for p in grp[1] + grp[2]}
    for n in ROWS:
        res, lg = collections.OrderedDict(), {}
        for _ in range(2):
            arm(grp, False)
            res.setdefault("off", []).append(timed(verify(n), a.reps))
            lg[False] = verify_lg(n)
            for v in vals:
                if var:
                    os.environ[var] = v
                arm(grp, True)
                res.setdefault(f"on {v}".strip(), []).append(timed(verify(n), a.reps))
                lg[True] = verify_lg(n)
        say(f"[ab] verify {n} row{'s' if n > 1 else ''} @ {P}, {grp[0]} " +
            " · ".join(f"{k} {statistics.median(x):.2f} ({'/'.join(f'{y:.2f}' for y in x)})" for k, x in res.items()) +
            f" ms · logits off vs on {'bitwise identical' if same(lg[False], lg[True]) else 'DIFFERENT'}")
    for p, w in was.items():
        E.patch(p, w)
for n in ROWS:
    w = timed(verify(n), a.reps)
    g = staged(verify(n), max(2, a.reps // 2))
    say(f"[prof] verify {n} row{'s' if n > 1 else ''} @ {P}: wall {w:.2f} ms · parts (synchronized, sum "
        f"{sum(g.values()):.2f}): " + " · ".join(f"{k} {v:.2f}" for k, v in g.items()))
# the source row at P − 1 again (the verifies above replaced it)
E.set_history(0, P - 1)
E.step([ids[P - 1]], [P - 1], [0], [0, 1], False)
# MODEL: draft_at is HY4's binding; GLM's drafter runs inside spec rounds (its round ms: tests/test_mtp.py, conc_prof)
if DRAFTS and hasattr(E, "draft_at"):
    w = timed(draft, a.reps)
    g = staged(draft, max(2, a.reps // 2))
    say(f"[prof] drafting ({DRAFTS} drafts) @ {P}: wall {w:.2f} ms · parts (synchronized, sum {sum(g.values()):.2f}): "
        + " · ".join(f"{k} {v:.2f}" for k, v in g.items()))
# the KV pool the room left would give (P125; reserve as serve.toml's memory_free_gib default)
tot = E.kv_pool_init(a.reserve if a.pool < 0 else a.pool, 0.0, False)
per = M.TOKEN_BYTES or 1.0  # MODEL: growing cache bytes a token on one rank (server/model.py)
say(f"[mem] KV pool with {a.reserve if a.pool < 0 else a.pool} GiB kept free: {tot} chunks = {tot * 2 / 1024:.1f} GiB a rank ≈ "
    f"{tot * 2 ** 21 / per / 1e6:.2f}M tokens ({per:.0f} B a token a rank)")
E.close()
