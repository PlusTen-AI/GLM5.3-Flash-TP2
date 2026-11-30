#!/usr/bin/env python3
"""test_mla.py — the mla family (engine/src/kernels/mla/): W_UK absorb → sparse MLA attention (fp8_ds_mla cache,
position split: partial + lse per rank) → merge → W_UV.

  python3 engine/tests/test_mla.py build      compile the binding only (no GPU work)
  python3 engine/tests/test_mla.py check      once each: the fp8 store vs a torch emulation of upstream's
                                              concat_and_cache_ds_mla (bitwise); the FP8 Q / P attention (G53_MLA_QP_FP8=1, set for this test) vs
                                              a torch emulation of upstream's FlashInfer 0.7.4 GLM53_NOPE math; the
                                              bf16 Q / P path (the engine default since 11-30) == the same kernels on a bf16
                                              cache of the dequantized rows (bitwise); two-rank split + merge vs full
                                              attention (bf16 and fp32 partials); kDec rows alone == batched (split,
                                              bitwise); prefill 4096 rows == 1000 + 3096 (split, bitwise)
  python3 engine/tests/test_mla.py time       ms vs floor, rank 0 of the split: decode M 1, mid 64, prefill 4096 rows
                                              at 128K, incl. the merge; attention FP8 Q/P and bf16 Q/P (engine default)

Synthetic inputs (no checkpoint). Lists in the indexer's format (indexer.h idx_merge: rows of 2056 + a count): ≤ 512
pools × 4 tokens of complete pools ascending, then the open pool's tail, −1 padding; rows of one sequence (and of a
64-row prefill block) share 7/8 of their pools. Caches through page tables (64-token pages, random page order).
Floor (tools/floor.py's model and constants): max(bytes / 273 GB/s, FLOPs / 90 TFLOPS); attention bytes = the distinct
rows the step's lists touch on this rank × 528 B. Timed calls are L2-cold (a 256 MiB read before each), median of 9.
"""
import os
os.environ["G53_MLA_QP_FP8"] = "1"  # the test starts on the FP8 Q / P path; bf16 cases pop it
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

H, HA, LAT, NOPE, V, LD, POOL = 32, 64, 512, 256, 256, 2056, 4
RB16, RB8 = 1024, 528
DEC, PF = 0, 1
BF = torch.bfloat16
PS = 6  # page shift
BW, TF = 273e9, 90e12
_m = None
E = torch.empty(0, device="cuda")


def mod():
    global _m
    if _m is None:
        _m = ext.load("mla", ["src/kernels/mla/mla.cu"], log=os.environ.get("G53_EXT_LOG", "/tmp/mla-build.log"))
    return _m


# ---- the fp8_ds_mla row (upstream csrc/cache_kernels.cu concat_and_cache_ds_mla, NoPE) ------------------------------
def fp8_rows_ref(x):
    """x [N, 512] bf16 → [N, 528] uint8 (torch emulation of upstream's writer)"""
    xf = x.float().view(-1, 4, 128)
    sc = torch.clamp(xf.abs().amax(-1) / 448.0, min=1e-4)
    sc = torch.exp2(torch.ceil(torch.log2(sc)))
    q = (xf / sc[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1, 512)
    return torch.cat([q, sc.contiguous().view(torch.uint8).reshape(-1, 16)], 1)


def fp8_rows_deq(rows):
    """[N, 528] uint8 → [N, 512] fp32 (e4m3 · s: exact in bf16)"""
    q = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 4, 128)
    sc = rows[:, 512:].contiguous().view(torch.float32).view(-1, 4, 1)
    return (q * sc).reshape(-1, 512)


# ---- inputs --------------------------------------------------------------------------------------------------------
def weights(g, heads):
    return (torch.randn(heads * 512, 512, generator=g, device="cuda") * 0.045).to(BF)


def owned(t, rank):
    return ((t >> 8) & 1) == rank


def local(t):
    return ((t >> 9) << 8) | (t & 255)


def tables(slots, tokens, g):
    """per slot a random order of its own physical pages: table [slots, pages] (pages of all slots disjoint)"""
    pages = (tokens + (1 << PS) - 1) >> PS
    perm = torch.randperm(slots * pages, generator=g, device="cuda").int()
    return perm.view(slots, pages).contiguous(), slots * pages << PS


def make_lists(pos, groups, g):
    """pos [M] int64, groups [M] (rows sharing 7/8 of their pools) → list [M, 2056] int32 + cnt [M]"""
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
            p = torch.unique(p)
            hist = (p[:, None] * POOL + torch.arange(POOL, device="cuda")[None]).flatten()
            n = hist.numel()
            out[r, :n] = hist.int()
            ts = int(cpools[r]) * POOL
            tail = torch.arange(ts, int(seq[r]), device="cuda")
            out[r, n:n + tail.numel()] = tail.int()
            cnt[r] = n + tail.numel()
    return out, cnt


class Case:
    """M rows of nseq sequences (consecutive positions at the context's end), each its own slot; per slot ctx random
    latent rows, stored by the kernel into: the full fp8 cache (split 1) and each rank's fp8 cache (split 2)"""

    def __init__(self, M, ctx, nseq, g, block=None, store=True):
        per = M // nseq
        self.M, self.ctx, self.nseq = M, ctx, nseq
        self.pos = torch.cat([torch.arange(ctx - per, ctx, device="cuda") for _ in range(nseq)])
        self.slot = torch.arange(nseq, device="cuda").repeat_interleave(per).int()
        groups = self.slot.long() if block is None else torch.arange(M, device="cuda") // block
        self.list = make_lists(self.pos, groups, g)
        self.q = torch.randn(M, HA * NOPE, generator=g, device="cuda").to(BF)
        self.tf, nf = tables(nseq, ctx, g)
        self.tr, nr = zip(*[tables(nseq, ctx // 2, g) for _ in range(2)])
        self.kv8 = torch.zeros(nf, RB8, dtype=torch.uint8, device="cuda")
        self.kr8 = [torch.zeros(n, RB8, dtype=torch.uint8, device="cuda") for n in nr]
        if store:
            m = mod()
            for s in range(nseq):
                x = torch.randn(ctx, LAT, generator=g, device="cuda").to(BF)
                sl = torch.full((ctx,), s, dtype=torch.int32, device="cuda")
                ps = torch.arange(ctx, dtype=torch.int32, device="cuda")
                m.kv_store(x, sl, ps, self.kv8, self.tf, PS, 0, 1, 0)
                for r in range(2):
                    m.kv_store(x, sl, ps, self.kr8[r], self.tr[r], PS, 0, 2, r)

    def rows(self, split=1, rank=0):
        """physical rows of the lists on that cache (−1: none / another rank's)"""
        t = self.list[0].long()
        valid = t >= 0
        tt = t.clamp(min=0)
        tab = self.tf if split == 1 else self.tr[rank]
        if split == 2:
            valid &= owned(tt, rank)
            tt = local(tt)
        pg = tab.long()[self.slot.long()[:, None], tt >> PS]
        return torch.where(valid, (pg << PS) | (tt & ((1 << PS) - 1)), torch.full_like(t, -1))


def sub(c, a, b):
    """rows a … b − 1 of a case's per-row inputs"""
    return c.q[a:b].contiguous(), (c.list[0][a:b].contiguous(), c.list[1][a:b].contiguous()), c.slot[a:b].contiguous()


def attn(q_lat, lst, slot, kv, table, split, rank, kind, ws, part_dtype=None, poison=False):
    M, Hq = q_lat.shape[0], q_lat.shape[1]
    o32 = torch.empty(M, Hq, LAT, device="cuda")
    o = torch.empty(M, Hq, LAT, dtype=BF, device="cuda")
    part = torch.empty(M, Hq, LAT, dtype=part_dtype, device="cuda") if part_dtype else E
    lse = torch.empty(M, Hq, device="cuda") if part_dtype else E
    if poison:
        for t in (o32, o, part, lse):
            if t.numel():
                t.fill_(float("nan"))
        ws.fill_(0xFF)
    if part_dtype:
        mod().attn(q_lat, lst[0], lst[1], slot, kv, table, PS, 0, split, rank, E, E, part, lse, ws, kind)
        return part, lse
    mod().attn(q_lat, lst[0], lst[1], slot, kv, table, PS, 0, split, rank, o, o32, E, E, ws, kind)
    return o, o32


def absorb(q, kvb, kind):
    Hq = kvb.shape[0] // 512
    ql = torch.empty(q.shape[0], Hq, LAT, dtype=BF, device="cuda")
    mod().absorb(q, kvb, ql, kind)
    return ql


def merge(parts, lses, heads):
    """the merge of this rank's heads [heads, heads + 32) from both ranks' [M, 64, 512] partials → (bf16, fp32)"""
    M = parts[0].shape[0]
    o = torch.empty(M, H, LAT, dtype=BF, device="cuda")
    o32 = torch.empty(M, H, LAT, device="cuda")
    p0, p1 = (p[:, heads:heads + H] for p in parts)
    l0, l1 = (x[:, heads:heads + H] for x in lses)
    mod().merge(p0, l0, p1, l1, o, o32)
    return o, o32


def bitwise(a, b):
    if a.shape != b.shape:
        return False
    v = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.uint8: torch.uint8}[a.dtype]
    return torch.equal(a.contiguous().view(v), b.contiguous().view(v))


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-30))


def ref_attn(ql, c, kv_deq):
    """fp32 attention of all 64 heads over the full (dequantized) cache"""
    rows = c.rows()
    out = torch.empty(ql.shape[0], HA, LAT, device="cuda")
    for r in range(ql.shape[0]):
        k = kv_deq[rows[r][rows[r] >= 0]]
        p = torch.softmax(ql[r].float() @ k.T / 16.0, -1)
        out[r] = p @ k
    return out


def emu_q8(ql, c):
    """torch emulation of upstream's FP8 Q / P attention (FlashInfer 0.7.4 sparse_mla_sm120 GLM53_NOPE) over the full
    fp8 cache (split 1): Q per (head, 128 dims) → e4m3 with a pow2 scale; scores per 128-dim tile (fp32) ·
    s_q · s_k summed in tile order, · log2 e / 16; blocks of 64 list positions, running max; P per (head, V chunk)
    scaled by max(w · s_k) / 448 → two e4m3 limbs; o = o · α + Σ (hi + lo) · k8 · sc; o / l"""
    M = ql.shape[0]
    q = ql.float().view(M, HA, 4, 128)
    raw = torch.clamp(q.abs().amax(-1), min=1e-4) / 448.0
    b = raw.view(torch.int32)
    b = torch.where((b & 0x7FFFFF) != 0, (b + 0x800000) & 0x7F800000, b)
    sq = b.view(torch.float32)
    q8 = (q * (1.0 / sq)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    C = torch.tensor(1.4426950408889634 * 0.0625, dtype=torch.float32, device="cuda")
    rows = c.rows()
    out = torch.empty(M, HA, LAT, device="cuda")
    e8 = lambda x: x.clamp(-448, 448).to(torch.float8_e4m3fn).float()  # noqa: E731
    for r in range(M):
        rr = rows[r][rows[r] >= 0]
        kb = c.kv8[rr]
        k8 = kb[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 4, 128)
        ks = kb[:, 512:].contiguous().view(torch.float32).view(-1, 4)
        acc = torch.einsum("hbd,nbd->hnb", q8[r], k8)
        t = acc * (sq[r][:, None, :] * ks[None])
        s2 = (((t[..., 0] + t[..., 1]) + t[..., 2]) + t[..., 3]) * C
        m = torch.full((HA,), float("-inf"), device="cuda")
        l = torch.zeros(HA, device="cuda")
        o = torch.zeros(HA, 4, 128, device="cuda")
        for b0 in range(0, s2.shape[1], 64):
            sb = s2[:, b0:b0 + 64]
            mn = torch.maximum(m, sb.amax(1))
            w = torch.exp2(sb - mn[:, None])
            al = torch.exp2(m - mn)
            l = l * al + w.sum(1)
            for vc in range(4):
                ws = w * ks[b0:b0 + 64, vc][None]
                sc = torch.clamp(ws.amax(1), min=1e-10) / 448.0
                wn = (ws * (1.0 / sc)[:, None]).clamp(-448, 448)
                hi = e8(wn)
                lo = e8(wn - hi)
                o[:, vc] = o[:, vc] * al[:, None] + ((hi + lo) @ k8[b0:b0 + 64, vc]) * sc[:, None]
            m = mn
        out[r] = (o / l[:, None, None]).view(HA, LAT)
    return out


def check():
    g = torch.Generator(device="cuda").manual_seed(1)
    m = mod()
    kvb64 = weights(g, HA)
    ws = torch.empty(m.ws_bytes(), dtype=torch.uint8, device="cuda")
    ok = True
    for kind, M, ctx, nseq, block in ((DEC, 64, 8192, 16, None), (PF, 256, 32768, 1, 64)):
        name = "dec M 64 (16 × 4) @8K" if kind == DEC else "prefill M 256 @32K"
        c = Case(M, ctx, nseq, g, block)
        ql = absorb(c.q, kvb64, kind)
        kv_deq = fp8_rows_deq(c.kv8)
        # 1. FP8 Q / P (G53_MLA_QP_FP8=1) vs the torch emulation of upstream's math; vs fp32 exact (for scale)
        o8, o328 = attn(ql, c.list, c.slot, c.kv8, c.tf, 1, 0, kind, ws, poison=True)
        e_emu = rel(o328, emu_q8(ql, c))
        e_ref = rel(o328, ref_attn(ql, c, kv_deq))
        # the bf16 Q / P path (engine default): fp8 cache == bf16 cache of the dequantized rows (bitwise)
        kv16 = kv_deq.to(BF).contiguous().view(torch.uint8).view(-1, RB16)
        os.environ.pop("G53_MLA_QP_FP8", None)
        ob8, ob328 = attn(ql, c.list, c.slot, c.kv8, c.tf, 1, 0, kind, ws, poison=True)
        os.environ["G53_MLA_QP_FP8"] = "1"
        o16, o3216 = attn(ql, c.list, c.slot, kv16, c.tf, 1, 0, kind, ws, poison=True)
        same = bitwise(ob8, o16) and bitwise(ob328, o3216)
        # 2. split + merge vs full
        errs = {}
        for pdt in (BF, torch.float32):
            parts, lses = zip(*[attn(ql, c.list, c.slot, c.kr8[r], c.tr[r], 2, r, kind, ws, pdt, True) for r in range(2)])
            mo = [merge(parts, lses, 32 * r) for r in range(2)]
            m32 = torch.cat([mo[0][1], mo[1][1]], 1)
            mbf = torch.cat([mo[0][0], mo[1][0]], 1)
            nan = bool(torch.isnan(m32).any())
            errs[pdt] = (rel(m32, o328), rel(mbf, o8), nan)
        good = same and e_emu < 1e-3 and not errs[BF][2] and not errs[torch.float32][2] and \
            errs[BF][0] < 6e-3 and errs[torch.float32][0] < 4e-3
        ok &= good
        print(f"[mla] {name}: FP8 Q/P vs upstream emulation {e_emu:.2e} (vs fp32 exact {e_ref:.2e}) · bf16-Q/P fallback "
              f"== bf16 cache of the dequantized rows (bitwise) {same} · split+merge vs full: bf16 part {errs[BF][0]:.2e} (o_lat {errs[BF][1]:.2e}), fp32 part "
              f"{errs[torch.float32][0]:.2e} (o_lat {errs[torch.float32][1]:.2e}) → {'OK' if good else 'FAIL'}")
        if kind == DEC:  # 3. batch invariance (split, rank 1): rows alone == 16-row batches == 64 rows
            pb, lb = attn(ql, c.list, c.slot, c.kr8[1], c.tr[1], 2, 1, DEC, ws, BF, True)
            inv = True
            for r in range(64):
                q1, l1, s1 = sub(c, r, r + 1)
                p1, x1 = attn(ql[r:r + 1].contiguous(), l1, s1, c.kr8[1], c.tr[1], 2, 1, DEC, ws, BF, True)
                inv &= bitwise(p1, pb[r:r + 1]) and bitwise(x1, lb[r:r + 1])
            for r0 in range(0, 64, 16):
                q1, l1, s1 = sub(c, r0, r0 + 16)
                p1, x1 = attn(ql[r0:r0 + 16].contiguous(), l1, s1, c.kr8[1], c.tr[1], 2, 1, DEC, ws, BF, True)
                inv &= bitwise(p1, pb[r0:r0 + 16]) and bitwise(x1, lb[r0:r0 + 16])
            ok &= inv
            print(f"[mla] dec split rows alone == 16-row batches == 64 rows (part, lse; poisoned): {'OK' if inv else 'FAIL'}")
        del c
    # 4. the store's bytes vs the emulation on fresh rows (codes and scales)
    x = (torch.randn(4096, LAT, generator=g, device="cuda") * torch.rand(4096, 1, generator=g, device="cuda") * 8).to(BF)
    kv = torch.zeros(4096, RB8, dtype=torch.uint8, device="cuda")
    ps = torch.arange(4096, dtype=torch.int32, device="cuda")
    m.kv_store(x, torch.zeros(4096, dtype=torch.int32, device="cuda"), ps, kv, E.int(), PS, 4096, 1, 0)
    exp = fp8_rows_ref(x)
    bad = int((kv != exp).any(1).sum())
    ok &= bad == 0
    print(f"[mla] fp8 store (4096 rows) vs torch emulation of concat_and_cache_ds_mla: {bad} rows differ → "
          f"{'OK' if bad == 0 else 'FAIL'}")
    # 5. prefill chunk split (split, rank 0): 4096 rows == 1000 + 3096
    c = Case(4096, 131072, 1, g, 64)
    ql = absorb(c.q, kvb64, PF)
    pa, la = attn(ql, c.list, c.slot, c.kr8[0], c.tr[0], 2, 0, PF, ws, BF, True)
    same = True
    for a, b in ((0, 1000), (1000, 4096)):
        q1, l1, s1 = sub(c, a, b)
        qc = absorb(q1, kvb64, PF)
        p1, x1 = attn(qc, l1, s1, c.kr8[0], c.tr[0], 2, 0, PF, ws, BF, True)
        same &= bitwise(p1, pa[a:b]) and bitwise(x1, la[a:b]) and bitwise(qc, ql[a:b])
    qd = torch.cat([absorb(c.q[a:a + 128].contiguous(), kvb64, DEC) for a in range(0, 256, 128)])
    bm = bitwise(qd, ql[:256])
    ok &= same and bm
    print(f"[mla] prefill split 4096 rows == 1000 + 3096 (bitwise): {'OK' if same else 'FAIL'} · "
          f"W_UK slab kernel == prefill tiles (64 heads): {'OK' if bm else 'FAIL'}")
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
        _flush.sum()  # read-only pass: L2 holds clean lines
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


def fill_fp8_cache(rows, g):
    """valid random fp8_ds_mla rows (codes without NaN, scales 2^-4) for timing"""
    kv = torch.randint(0, 256, (rows, RB8), dtype=torch.uint8, generator=g, device="cuda") & 0x77
    kv[:, 512:] = torch.full((rows, 4), 2.0 ** -4, device="cuda").view(torch.uint8)
    return kv


def time_all():
    g = torch.Generator(device="cuda").manual_seed(2)
    m = mod()
    kvb64, kvb32 = weights(g, HA), weights(g, H)
    ws = torch.zeros(m.ws_bytes(), dtype=torch.uint8, device="cuda")
    print("[mla] rank 0 of the split, fp8 cache, 64 heads over its own tokens, bf16 partials; ms (L2-cold, median of 9)"
          " measured / floor")
    hdr = ("absorb64", "attn FP8 Q/P", "attn bf16 Q/P", "merge bf16", "vup")
    print(f"{'regime':<18}{'ctx':>6}  " + "  ".join(f"{h:>16}" for h in hdr))
    for ctx in (131072,):
        for name, M, nseq, kind, block in (("decode M 1", 1, 1, DEC, None), ("mid M 64 (16×4)", 64, 16, DEC, None),
                                           ("prefill 4096", 4096, 1, PF, 64)):
            c = Case(M, ctx, nseq, g, block, store=False)
            # one physical page set (ctx / 2 rank-local tokens) shared by every slot through its own random page order
            pages = (ctx // 2) >> PS
            c.tr = [torch.stack([torch.randperm(pages, generator=g, device="cuda") for _ in range(nseq)]).int()
                    .contiguous() for _ in range(2)]
            c.kr8 = [fill_fp8_cache(pages << PS, g), None]
            ql = absorb(c.q, kvb64, kind)
            part = torch.empty(M, HA, LAT, dtype=BF, device="cuda")
            p32 = torch.empty(M, HA, LAT, device="cuda")
            lse = torch.empty(M, HA, device="cuda")
            ol = torch.empty(M, H, LAT, dtype=BF, device="cuda")
            o = torch.empty(M, H * V, dtype=BF, device="cuda")
            ql64 = torch.empty(M, HA, LAT, dtype=BF, device="cuda")
            ql32 = torch.empty(M, H, LAT, dtype=BF, device="cuda")
            f_att = lambda: m.attn(ql, c.list[0], c.list[1], c.slot, c.kr8[0], c.tr[0], PS, 0, 2, 0, E, E, part, lse,  # noqa: E731
                                   ws, kind)

            def f_att16():
                os.environ.pop("G53_MLA_QP_FP8", None)
                f_att()
                os.environ["G53_MLA_QP_FP8"] = "1"

            fns = [lambda: m.absorb(c.q, kvb64, ql64, kind), f_att, f_att16,
                   lambda: m.merge(part[:, :H], lse[:, :H], part[:, H:], lse[:, H:], ol, E),
                   lambda: m.vup(ol, kvb32, o, kind)]
            for f in fns:
                f()
            t = [cold_ms(f) for f in fns]
            rows = c.rows(2, 0)
            keys = int((rows >= 0).sum())
            uniq = int(torch.unique(rows[rows >= 0]).numel())
            wuk = HA * 256 * 512 * 2
            fa = floor_ms(uniq * RB8 + M * HA * LAT * 4, 4 * keys * HA * LAT)  # at the bf16 MMA rate
            fl = [floor_ms(wuk + M * HA * (NOPE + LAT) * 2, 2 * M * HA * NOPE * LAT),
                  max(floor_ms(uniq * RB8 + M * HA * LAT * 4, 0), fa / 2 * 1.5),  # e4m3 MMA 2×, P in two limbs
                  fa, floor_ms(M * H * LAT * (2 + 2 + 2), 0),
                  floor_ms(wuk // 2 + M * H * (LAT + V) * 2, 2 * M * H * LAT * V)]
            cells = "  ".join(f"{a:8.3f} / {b:5.3f}" for a, b in zip(t, fl))
            print(f"{name:<18}{ctx >> 10:>5}K  {cells}   (rank-0 rows {uniq}, keys {keys})")
            del c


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
