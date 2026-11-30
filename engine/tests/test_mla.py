#!/usr/bin/env python3
"""test_mla.py — the mla family (engine/src/kernels/mla/): W_UK absorb → sparse MLA attention → W_UV, both step kinds.

  python3 engine/tests/test_mla.py build      compile the binding only (no GPU work)
  python3 engine/tests/test_mla.py check      one correctness check vs torch (fp32 reference of the official op, both
                                              kinds), one batch-invariance check (kDec: rows alone == batched,
                                              bitwise; workspace / outputs poisoned with NaN), one prefill chunk split
                                              (bitwise), bmm kDec == bmm prefill tiles (bitwise)
  python3 engine/tests/test_mla.py time       ms vs floor: decode M 1, mid 64, prefill 4096 rows at contexts 128K / 1M

Synthetic inputs (random weights / cache rows with checkpoint-like scales; no checkpoint needed). Lists in the
indexer's format (indexer.h idx_merge: rows of 2056, a count): ≤ 512 pools × 4 tokens of complete pools ascending,
then the open pool's tail tokens, −1 padding; rows of one sequence (and of a 64-row prefill block) share 7/8 of their pools (neighbouring queries select
similar pools), the rest random. The cache through a page table (64-token pages, a random page order).
Floor (tools/floor.py's model and constants): max(bytes / 273 GB/s, FLOPs / 90 TFLOPS); bytes = the op's weights
(W_UK / W_UV 8 MiB each a rank) or the distinct cache rows the step's lists touch (1 KiB each), FLOPs = 2 per MAC on
the tensor cores. Timed calls are L2-cold (a 256 MiB read before each), median of 9.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

H, LAT, NOPE, V, LD, POOL = 32, 512, 256, 256, 2056, 4
DEC, PF = 0, 1
BF = torch.bfloat16
PAGE_SHIFT = 6
BW, TF = 273e9, 90e12
_m = None


def mod():
    global _m
    if _m is None:
        _m = ext.load("mla", ["src/kernels/mla/mla.cu"], log=os.environ.get("G53_EXT_LOG", "/tmp/mla-build.log"))
    return _m


# ---- inputs --------------------------------------------------------------------------------------------------------
def weights(g):
    # kv_b_proj rank slice [32·512, 512] bf16; checkpoint-like magnitude (std ~ 1/sqrt(512))
    return (torch.randn(H * 512, 512, generator=g, device="cuda") * 0.045).to(BF)


def make_cache(ctx, slots, g):
    """physical rows = ctx (all slots map onto them through their own random page orders) → kv, table"""
    pages = (ctx + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT
    kv = torch.randn(pages << PAGE_SHIFT, LAT, generator=g, device="cuda").to(BF)
    table = torch.stack([torch.randperm(pages, generator=g, device="cuda") for _ in range(slots)]).int().contiguous()
    return kv, table


def make_lists(pos, groups, g):
    """pos [M] int64 (row positions), groups [M] (rows sharing 7/8 of their pools) → list [M, 2056] int32 + cnt [M]
    in the indexer's format (kernels/indexer/indexer.h idx_merge): selected pools' tokens ascending, then the tail, −1"""
    M = pos.shape[0]
    out = torch.full((M, LD), -1, dtype=torch.int32, device="cuda")
    cnt = torch.zeros(M, dtype=torch.int32, device="cuda")
    seq = pos + 1
    cpools = seq // POOL
    for gid in torch.unique(groups).tolist():
        rows = (groups == gid).nonzero().flatten()
        P = int(cpools[rows].min())
        base = torch.arange(P, device="cuda") if P <= 512 else torch.randperm(P, generator=g, device="cuda")[:512]
        for r in rows.tolist():
            p = base.clone()
            if P > 512:
                p[-64:] = torch.randint(0, P, (64,), generator=g, device="cuda")
            p = torch.unique(p)  # sorted, distinct
            hist = (p[:, None] * POOL + torch.arange(POOL, device="cuda")[None]).flatten()
            n = hist.numel()
            out[r, :n] = hist.int()
            ts = int(cpools[r]) * POOL
            tail = torch.arange(ts, int(seq[r]), device="cuda")
            out[r, n:n + tail.numel()] = tail.int()
            cnt[r] = n + tail.numel()
    return out, cnt


def phys_rows(list_, slot, table):
    t = list_[0].long()
    valid = t >= 0
    tt = t.clamp(min=0)
    pg = table.long()[slot.long()[:, None], tt >> PAGE_SHIFT]
    return torch.where(valid, (pg << PAGE_SHIFT) | (tt & ((1 << PAGE_SHIFT) - 1)), torch.full_like(t, -1))


# ---- reference (fp32; the official op's rounding points: bf16 q_lat, bf16 o_lat, bf16 o) -------------------------
def ref(q, kvb, list_, slot, kv, table):
    M = q.shape[0]
    W = kvb.float().view(H, 512, 512)
    wuk, wuv = W[:, :NOPE, :], W[:, NOPE:, :]  # [h][k][n], [h][v][n]
    ql = torch.einsum("mhk,hkn->mhn", q.float().view(M, H, NOPE), wuk).to(BF)
    rows = phys_rows(list_, slot, table)
    o_lat = torch.empty(M, H, LAT, device="cuda")
    for r in range(M):
        rr = rows[r][rows[r] >= 0]
        c = kv[rr].float()
        s = ql[r].float() @ c.T / 16.0
        p = torch.softmax(s, dim=-1)
        o_lat[r] = p @ c
    o = torch.einsum("mhn,hvn->mhv", o_lat.to(BF).float(), wuv).to(BF).reshape(M, H * V)
    return ql, o_lat, o


# ---- runs ----------------------------------------------------------------------------------------------------------
def run(q, kvb, list_, slot, kv, table, kind, ws, poison=False):
    m = mod()
    M = q.shape[0]
    ql = torch.empty(M, H, LAT, dtype=BF, device="cuda")
    ol = torch.empty(M, H, LAT, dtype=BF, device="cuda")
    o32 = torch.empty(M, H, LAT, device="cuda")
    o = torch.empty(M, H * V, dtype=BF, device="cuda")
    if poison:
        for t in (ql, ol, o32, o):
            t.fill_(float("nan"))
        ws.fill_(0xFF)  # NaN floats
    m.absorb(q, kvb, ql, kind)
    m.attn(ql, list_[0], list_[1], slot, kv, table, PAGE_SHIFT, 0, ol, o32, ws, kind)
    m.vup(ol, kvb, o, kind)
    return ql, ol, o32, o


def sub(list_, a, b):
    return list_[0][a:b].contiguous(), list_[1][a:b].contiguous()


def bitwise(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16) if a.dtype == BF else a.view(torch.int32),
                                              b.view(torch.int16) if b.dtype == BF else b.view(torch.int32))


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-30))


def setup(M, ctx, nseq, g, block=None):
    """M rows of nseq sequences (consecutive positions at the context's end), each its own slot"""
    per = M // nseq
    pos = torch.cat([torch.arange(ctx - per, ctx, device="cuda") for _ in range(nseq)])
    slot = torch.arange(nseq, device="cuda").repeat_interleave(per).int()
    groups = slot.long() if block is None else torch.arange(M, device="cuda") // block
    kv, table = make_cache(ctx, nseq, g)
    list_ = make_lists(pos, groups, g)
    q = (torch.randn(M, H * NOPE, generator=g, device="cuda") * 1.0).to(BF)
    return q, list_, slot, kv, table  # list_ = (list, cnt)


def check():
    g = torch.Generator(device="cuda").manual_seed(1)
    kvb = weights(g)
    ws = torch.empty(mod().ws_bytes(), dtype=torch.uint8, device="cuda")
    ok = True
    # 1. correctness vs torch: kDec (64 rows: 16 sequences × 4) and kPrefill (256 rows) at 32K
    for kind, M, nseq, block in ((DEC, 64, 16, None), (PF, 256, 1, 64)):
        q, list_, slot, kv, table = setup(M, 32768, nseq, g, block)
        ql, ol, o32, o = run(q, kvb, list_, slot, kv, table, kind, ws, poison=True)
        rq, rol, ro = ref(q, kvb, list_, slot, kv, table)
        e_q, e_ol, e_o32, e_o = rel(ql, rq), rel(ol, rol), rel(o32, rol), rel(o, ro)
        nan = any(bool(torch.isnan(t.float()).any()) for t in (ql, ol, o32, o))
        # bounds: q_lat / o within a bf16 rounding (2^-8 of max) + fp32 order; o_lat fp32 within bf16-P level (~3e-3)
        good = not nan and e_q < 8e-3 and e_o32 < 4e-3 and e_ol < 8e-3 and e_o < 1.5e-2
        ok &= good
        print(f"[mla] vs torch {'dec' if kind == DEC else 'prefill'} M {M}: max err / max |ref| q_lat {e_q:.2e} · "
              f"o_lat fp32 {e_o32:.2e} · o_lat bf16 {e_ol:.2e} · o {e_o:.2e} · NaN {nan} → {'OK' if good else 'FAIL'}")
    # 2. batch invariance (kDec): 64 rows (G = 1) == each row alone (G = 17) == 16-row sub-batches (G = 3), bitwise
    q, list_, slot, kv, table = setup(64, 131072, 16, g)
    _, olb, o32b, ob = run(q, kvb, list_, slot, kv, table, DEC, ws, poison=True)
    same = True
    for r in range(64):
        _, ol1, o321, o1 = run(q[r:r + 1], kvb, sub(list_, r, r + 1), slot[r:r + 1], kv, table, DEC, ws, poison=True)
        same &= bitwise(ol1, olb[r:r + 1]) and bitwise(o321, o32b[r:r + 1]) and bitwise(o1, ob[r:r + 1])
    for r0 in range(0, 64, 16):
        _, ol16, o3216, o16 = run(q[r0:r0 + 16], kvb, sub(list_, r0, r0 + 16), slot[r0:r0 + 16], kv, table, DEC, ws, True)
        same &= bitwise(ol16, olb[r0:r0 + 16]) and bitwise(o3216, o32b[r0:r0 + 16]) and bitwise(o16, ob[r0:r0 + 16])
    ok &= same
    print(f"[mla] dec rows alone == 16-row batches == 64 rows (o_lat, o32, o; poisoned): {'OK' if same else 'FAIL'}")
    # 3. prefill chunk split: 4096 rows at once == 1000 + 3096 (bitwise); bmm prefill tiles == kDec slab kernel
    q, list_, slot, kv, table = setup(4096, 131072, 1, g, 64)
    qla, ola, o32a, oa = run(q, kvb, list_, slot, kv, table, PF, ws, poison=True)
    same = True
    for a, b in ((0, 1000), (1000, 4096)):
        qlc, olc, o32c, oc = run(q[a:b], kvb, sub(list_, a, b), slot[a:b], kv, table, PF, ws, poison=True)
        same &= bitwise(olc, ola[a:b]) and bitwise(o32c, o32a[a:b]) and bitwise(oc, oa[a:b]) and bitwise(qlc, qla[a:b])
    qld = torch.cat([run(q[a:a + 128], kvb, sub(list_, a, a + 128), slot[a:a + 128], kv, table, DEC, ws)[0]
                     for a in range(0, 256, 128)])
    od = torch.empty(256, H * V, dtype=BF, device="cuda")
    mod().vup(ola[:256].contiguous(), kvb, od, DEC)
    bm = bitwise(qld, qla[:256]) and bitwise(od, oa[:256])
    ok &= same and bm
    print(f"[mla] prefill 4096 rows == 1000 + 3096 (bitwise): {'OK' if same else 'FAIL'} · "
          f"W_UK / W_UV slab kernel == prefill tiles: {'OK' if bm else 'FAIL'}")
    print(f"[mla] check {'OK' if ok else 'FAIL'}")
    return ok


# ---- timing ----------------------------------------------------------------------------------------------------------
_flush = None


def cold_ms(fn, reps=9):
    global _flush
    if _flush is None:
        _flush = torch.ones(64 << 20, dtype=torch.int32, device="cuda")
    ts = []
    for _ in range(reps):
        _flush.sum()  # read-only pass: L2 holds clean lines (a write pass leaves ~L2 of dirty lines to drain)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def floor_ms(bytes_, flops):
    return max(bytes_ / BW, flops / TF) * 1e3


def time_all():
    g = torch.Generator(device="cuda").manual_seed(2)
    kvb = weights(g)
    m = mod()
    ws = torch.zeros(m.ws_bytes(), dtype=torch.uint8, device="cuda")
    print("[mla] ms (L2-cold, median of 9) vs floor — per rank, 32 heads; keys = valid list entries a row")
    print(f"{'regime':<18}{'ctx':>6}  {'absorb':>14}  {'attn':>14}  {'vup':>14}  {'sum':>14}")
    for ctx in (131072, 1 << 20):
        for name, M, nseq, kind, block in (("decode M 1", 1, 1, DEC, None), ("mid M 64 (16×4)", 64, 16, DEC, None),
                                           ("prefill 4096", 4096, 1, PF, 64)):
            q, list_, slot, kv, table = setup(M, ctx, nseq, g, block)
            ql = torch.empty(M, H, LAT, dtype=BF, device="cuda")
            ol = torch.empty_like(ql)
            o = torch.empty(M, H * V, dtype=BF, device="cuda")
            none = torch.empty(0, device="cuda")
            f_abs = lambda: m.absorb(q, kvb, ql, kind)  # noqa: E731
            f_att = lambda: m.attn(ql, list_[0], list_[1], slot, kv, table, PAGE_SHIFT, 0, ol, none, ws, kind)  # noqa: E731
            f_vup = lambda: m.vup(ol, kvb, o, kind)  # noqa: E731

            def f_all():
                f_abs(), f_att(), f_vup()

            f_all()
            t = [cold_ms(f) for f in (f_abs, f_att, f_vup, f_all)]
            rows = phys_rows(list_, slot, table)
            keys = int((rows >= 0).sum())
            uniq = int(torch.unique(rows[rows >= 0]).numel())
            wb = H * 256 * 512 * 2
            fl = [floor_ms(wb + M * H * (NOPE + LAT) * 2, 2 * M * H * NOPE * LAT),
                  floor_ms(uniq * LAT * 2 + 2 * M * H * LAT * 2, 4 * keys * H * LAT),
                  floor_ms(wb + M * H * (LAT + V) * 2, 2 * M * H * LAT * V)]
            fl.append(sum(fl))
            cells = "  ".join(f"{a:6.3f} / {b:5.3f}" for a, b in zip(t, fl))
            print(f"{name:<18}{ctx >> 10:>5}K  {cells}   (distinct rows {uniq}, keys {keys})")
            del kv, table


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if what == "build":
        mod()
        print("[mla] build OK")
    elif what == "check":
        sys.exit(0 if check() else 1)
    elif what == "time":
        time_all()
    else:
        sys.exit(__doc__)
