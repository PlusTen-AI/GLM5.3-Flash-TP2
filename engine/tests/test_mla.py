#!/usr/bin/env python3
"""test_mla.py — the mla family (engine/src/kernels/mla/): W_UK absorb → sparse MLA attention (fp8_ds_mla cache,
position split: partial + lse per rank) → merge → W_UV.

  python3 engine/tests/test_mla.py build      compile the binding only (no GPU work)
  python3 engine/tests/test_mla.py check      once each: the fp8 store vs a torch emulation of upstream's
                                              concat_and_cache_ds_mla (bitwise); the FP8 Q / P attention (P2035 on, P2036 off: set for this test) vs
                                              a torch emulation of upstream's FlashInfer 0.7.4 GLM53_NOPE math; the
                                              bf16 Q / P path (the engine default since 11-30) == the same kernels on a bf16
                                              cache of the dequantized rows (bitwise); two-rank split + merge vs full
                                              attention (bf16 and fp32 partials); kDec rows alone == batched (split,
                                              bitwise); prefill 4096 rows == 1000 + 3096 (split, bitwise)
                                              then check2(): P2016 / P2017 / P2018 / P2019 == base bitwise, FP8 Q / P
                                              prefill (P2028) vs its emulation, chunk splits, the prefill V-space merge
  python3 engine/tests/test_mla.py time       the one ms table vs floor (time_all): M 1, 6, 24 (4 × 6 @8K), 64, prefill 4096

Synthetic inputs (no checkpoint). Lists in the indexer's format (indexer.h idx_merge: rows of 2056 + a count): ≤ 512
pools × 4 tokens of complete pools ascending, then the open pool's tail, −1 padding; rows of one sequence (and of a
64-row prefill block) share 7/8 of their pools. Caches through page tables (64-token pages, random page order).
Floor (tools/floor.py's model and constants): max(bytes / 273 GB/s, FLOPs / 90 TFLOPS); attention bytes = the distinct
rows the step's lists touch on this rank × 528 B. Timed calls are L2-cold (a 256 MiB read before each), median of 9.
"""
import os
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
        _m = ext.load("mla", ["src/kernels/mla/mla.cu", "src/model/patches.cc"], log=os.environ.get("G53_EXT_LOG", "/tmp/mla-build.log"))
        qp_fp8(True, _m)  # the test starts on the FP8 Q / P path (both kinds); bf16 cases switch it
    return _m


def qp_fp8(on, m=None):
    """Q / P in FP8 for both step kinds (P2035 mla_dec_qp8 on, P2036 mla_pf_qp16 off) or bf16 for both (P2035 off,
    P2036 on) — the old G53_MLA_QP_FP8=1 / =0"""
    m = m or mod()
    m.patch("mla_dec_qp8", on)
    m.patch("mla_pf_qp16", not on)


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
        # 1. FP8 Q / P (P2035 on) vs the torch emulation of upstream's math; vs fp32 exact (for scale)
        o8, o328 = attn(ql, c.list, c.slot, c.kv8, c.tf, 1, 0, kind, ws, poison=True)
        e_emu = rel(o328, emu_q8(ql, c))
        e_ref = rel(o328, ref_attn(ql, c, kv_deq))
        # the bf16 Q / P path (engine default): fp8 cache == bf16 cache of the dequantized rows (bitwise)
        kv16 = kv_deq.to(BF).contiguous().view(torch.uint8).view(-1, RB16)
        qp_fp8(False)
        ob8, ob328 = attn(ql, c.list, c.slot, c.kv8, c.tf, 1, 0, kind, ws, poison=True)
        qp_fp8(True)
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


# ---- session 2 (stage 4): the new forms vs the base, ms vs floor ------------------------------------------------------
def with_patch(name, on, fn):
    m = mod()
    was = m.patch_on(name)
    m.patch(name, on)
    try:
        return fn()
    finally:
        m.patch(name, was)


def bf16_qp(fn):
    """run fn on the bf16 Q / P path (both kinds; the engine's decode default — prefill defaults to FP8 Q / P)"""
    qp_fp8(False)
    try:
        return fn()
    finally:
        qp_fp8(True)


def emu_q8pf(ql, c, rank, rows_idx=None):
    """torch emulation of the FP8 Q / P prefill rule (p631_q8pf.cuh) on rank `rank` of the split: the row's valid
    entries on that rank in list order, blocks of 64 from the first, one online softmax; upstream's Q / score / P math
    (as emu_q8) → (o / l [M, 64, 512], lse [M, 64] base 2)"""
    M = ql.shape[0]
    q = ql.float().view(M, HA, 4, 128)
    raw = torch.clamp(q.abs().amax(-1), min=1e-4) / 448.0
    b = raw.view(torch.int32)
    b = torch.where((b & 0x7FFFFF) != 0, (b + 0x800000) & 0x7F800000, b)
    sq = b.view(torch.float32)
    q8 = (q * (1.0 / sq)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    C = torch.tensor(1.4426950408889634 * 0.0625, dtype=torch.float32, device="cuda")
    rows = c.rows(2, rank)
    kv = c.kr8[rank]
    idx = range(M) if rows_idx is None else rows_idx
    out = torch.zeros(M, HA, LAT, device="cuda")
    lse = torch.full((M, HA), float("-inf"), device="cuda")
    e8 = lambda x: x.clamp(-448, 448).to(torch.float8_e4m3fn).float()  # noqa: E731
    for r in idx:
        rr = rows[r][rows[r] >= 0]
        if rr.numel() == 0:
            continue
        kb = kv[rr]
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
                ws_ = w * ks[b0:b0 + 64, vc][None]
                sc = torch.clamp(ws_.amax(1), min=1e-10) / 448.0
                wn = (ws_ * (1.0 / sc)[:, None]).clamp(-448, 448)
                hi = e8(wn)
                lo = e8(wn - hi)
                o[:, vc] = o[:, vc] * al[:, None] + ((hi + lo) @ k8[b0:b0 + 64, vc]) * sc[:, None]
            m = mn
        out[r] = (o / l[:, None, None]).view(HA, LAT)
        lse[r] = m + torch.log2(l)
    return out, lse


def check_vspace(g):
    """the engine's prefill merge (layer.cc mla.vuph / mla.merge): each rank's bf16 partial of all 64 heads through
    W_UV (mla_vup_heads), the peer's 32 heads in a 64 × 512 row (the exchange's QX layout, its own stride), merged by
    mla_merge_v → V of the rank's heads; vs fp32 exact (W_UV on the exact attention) and vs the decode path's order
    (merge → o_lat bf16 → W_UV); bf16 Q / P (the sensitive case)"""
    m = mod()
    M = 256
    kvb64 = weights(g, HA)
    ws = torch.zeros(m.ws_bytes(), dtype=torch.uint8, device="cuda")
    c = Case(M, 32768, 1, g, 64)
    ql = absorb(c.q, kvb64, PF)
    parts, lses = zip(*[bf16_qp(lambda: attn(ql, c.list, c.slot, c.kr8[r], c.tr[r], 2, r, PF, ws, BF)) for r in range(2)])
    vs = []
    for r in range(2):
        v = torch.empty(M, HA * V, dtype=BF, device="cuda")
        m.vup_heads(parts[r].contiguous(), kvb64, v, PF)
        vs.append(v)
    new, cur, same = [], [], True
    for r in range(2):
        qx = torch.full((M, HA * LAT), float("nan"), dtype=BF, device="cuda")
        qx[:, (1 - r) * H * V:(2 - r) * H * V] = vs[1 - r][:, r * H * V:(r + 1) * H * V]
        own, peer = vs[r][:, r * H * V:(r + 1) * H * V], qx[:, (1 - r) * H * V:(2 - r) * H * V]
        p0, p1 = (own, peer) if r == 0 else (peer, own)
        l0, l1 = (x[:, 32 * r:32 * r + 32] for x in lses)
        o = torch.empty(M, H * V, dtype=BF, device="cuda")
        m.merge_v(p0, l0, p1, l1, o)
        o2 = torch.empty(M, H * V, dtype=BF, device="cuda")
        m.merge_v(p0.contiguous(), l0, p1.contiguous(), l1, o2)
        same &= bitwise(o, o2)
        new.append(o)
        ol, _ = merge(parts, lses, 32 * r)
        oc = torch.empty(M, H * V, dtype=BF, device="cuda")
        m.vup(ol, kvb64[r * H * 512:(r + 1) * H * 512].contiguous(), oc, PF)
        cur.append(oc)
    ex = ref_attn(ql, c, fp8_rows_deq(c.kv8))
    wuv = kvb64.float().view(HA, 512, 512)[:, 256:]  # [h][v][n]
    vx = torch.einsum("mhn,hvn->mhv", ex, wuv).reshape(M, HA * V)
    en, ec = rel(torch.cat(new, 1), vx), rel(torch.cat(cur, 1), vx)
    good = same and en < 2 * ec
    print(f"[mla] V-space merge (prefill M {M} @32K, bf16 Q/P): vs fp32 exact {en:.2e} · decode order {ec:.2e} · "
          f"strided == packed (bitwise) {'yes' if same else 'NO'} → {'OK' if good else 'FAIL'}")
    return good


def check2():
    """the session-2 forms: P2016 (prefill, bf16 Q / P) == base bitwise — split 2 both ranks, 4096 rows @128K (and its
    rows as 1000 + 3096 calls), 4096 rows from position 0 (short rows, rank-1 rows without own keys); FP8 Q / P prefill
    (P2028) vs its torch emulation per rank + 1000 + 3096 bitwise; P2017 (kDec) == base bitwise at M 1, 6, 24, 64"""
    g = torch.Generator(device="cuda").manual_seed(3)
    m = mod()
    kvb64 = weights(g, HA)
    ws = torch.empty(m.ws_bytes(), dtype=torch.uint8, device="cuda")
    ok = True
    for ctx in (131072, 4096):
        c = Case(4096, ctx, 1, g, 64)
        ql = absorb(c.q, kvb64, PF)
        same = True
        for r in range(2):
            pb, lb = bf16_qp(lambda: with_patch("mla_pf_ws", False, lambda: attn(ql, c.list, c.slot, c.kr8[r], c.tr[r],
                                                                                2, r, PF, ws, BF, True)))
            pp, lp = bf16_qp(lambda: with_patch("mla_pf_ws", True, lambda: attn(ql, c.list, c.slot, c.kr8[r], c.tr[r],
                                                                               2, r, PF, ws, BF, True)))
            same &= bitwise(pb, pp) and bitwise(lb, lp)
            if ctx == 131072 and r == 0:
                for a, b in ((0, 1000), (1000, 4096)):
                    q1, l1, s1 = sub(c, a, b)
                    p1, x1 = bf16_qp(lambda: with_patch("mla_pf_ws", True, lambda: attn(
                        ql[a:b].contiguous(), l1, s1, c.kr8[0], c.tr[0], 2, 0, PF, ws, BF, True)))
                    same &= bitwise(p1, pb[a:b]) and bitwise(x1, lb[a:b])
        ok &= same
        print(f"[mla] P2016 prefill 4096 rows @{ctx >> 10}K == base (both ranks{', and as 1000 + 3096' if ctx == 131072 else ''}; "
              f"bitwise, poisoned): {'OK' if same else 'FAIL'}")
        del c
    # P2028: FP8 Q / P prefill (P2036 off) vs its torch emulation per rank; merged vs fp32 exact (scale)
    for M, ctx, picks in ((256, 32768, None), (4096, 4096, [0, 1, 2, 63, 255, 256, 257, 511, 1000, 2047, 2048, 4095])):
        c = Case(M, ctx, 1, g, 64)
        ql = absorb(c.q, kvb64, PF)
        parts, lses, errs, ers = [], [], [], []
        for r in range(2):
            pr, lr_ = attn(ql, c.list, c.slot, c.kr8[r], c.tr[r], 2, r, PF, ws, torch.float32, True)
            eo, el = emu_q8pf(ql, c, r, picks)
            sel = torch.arange(M, device="cuda") if picks is None else torch.tensor(picks, device="cuda")
            errs.append(rel(pr[sel], eo[sel]))
            fin = torch.isfinite(el[sel])
            ers.append(float((lr_[sel][fin] - el[sel][fin]).abs().max()) if bool(fin.any()) else 0.0)
            ers.append(float((torch.isfinite(lr_[sel]) != fin).sum()))
            parts.append(pr), lses.append(lr_)
        mo = [merge(parts, lses, 32 * r) for r in range(2)]
        m32 = torch.cat([mo[0][1], mo[1][1]], 1)
        sel = torch.arange(M, device="cuda") if picks is None else torch.tensor(picks, device="cuda")
        full_rows = c.rows()[sel]

        class Sel:
            def rows(self):
                return full_rows
        ex = ref_attn(ql[sel], Sel(), fp8_rows_deq(c.kv8))
        good = max(errs) < 1e-3 and ers[0] < 1e-3 and ers[2] < 1e-3 and ers[1] == 0 and ers[3] == 0
        ok &= good
        print(f"[mla] P2028 FP8 Q/P prefill M {M} @{ctx >> 10}K{' (rows ' + str(len(picks)) + ')' if picks else ''}: vs "
              f"emulation part {errs[0]:.2e} / {errs[1]:.2e}, lse {ers[0]:.1e} / {ers[2]:.1e} (inf mismatches "
              f"{int(ers[1])} / {int(ers[3])}) · merged vs fp32 exact {rel(m32[sel], ex):.2e} → {'OK' if good else 'FAIL'}")
        del c
    c = Case(4096, 131072, 1, g, 64)
    ql = absorb(c.q, kvb64, PF)
    pa, la = attn(ql, c.list, c.slot, c.kr8[0], c.tr[0], 2, 0, PF, ws, BF, True)
    same = True
    for a, b in ((0, 1000), (1000, 4096)):
        q1, l1, s1 = sub(c, a, b)
        p1, x1 = attn(ql[a:b].contiguous(), l1, s1, c.kr8[0], c.tr[0], 2, 0, PF, ws, BF, True)
        same &= bitwise(p1, pa[a:b]) and bitwise(x1, la[a:b])
    ok &= same
    print(f"[mla] P2028 prefill 4096 rows @128K == 1000 + 3096 (bitwise): {'OK' if same else 'FAIL'}")
    del c
    # P2018 (cp.async producer) and P2019 (with P2018: trims) == base bitwise: FP8 Q / P prefill 4096 rows @128K and @4K
    # (short rows, rank-1 rows without own keys), both ranks, poisoned
    same = True
    for ctx in (131072, 4096):
        c = Case(4096, ctx, 1, g, 64)
        ql = absorb(c.q, kvb64, PF)
        for r in range(2):
            f = lambda: attn(ql, c.list, c.slot, c.kr8[r], c.tr[r], 2, r, PF, ws, BF, True)  # noqa: E731
            pb, lb = with_patch("mla_pf8_cpa", False, f)
            for trim in (False, True):
                pp_, lp = with_patch("mla_pf8_cpa", True, lambda: with_patch("mla_pf8_trim", trim, f))
                same &= bitwise(pb, pp_) and bitwise(lb, lp)
        del c
    ok &= same
    print(f"[mla] P2018, P2018 + P2019 FP8 Q/P prefill 4096 rows @128K, @4K == base (both ranks; bitwise, poisoned): "
          f"{'OK' if same else 'FAIL'}")
    # P2017 (kDec, bf16 Q / P) == base bitwise: M 1 (pieces), 6, 24 (4 × 6), 64 (16 × 4) @8K, both ranks, poisoned ws
    same = True
    for M, nseq in ((1, 1), (6, 1), (24, 4), (64, 16)):
        c = Case(M, 8192, nseq, g)
        ql = absorb(c.q, kvb64, DEC)
        for r in range(2):
            pb, lb = bf16_qp(lambda: with_patch("mla_dec_ws", False, lambda: attn(ql, c.list, c.slot, c.kr8[r], c.tr[r],
                                                                                 2, r, DEC, ws, BF, True)))
            pp_, lp = bf16_qp(lambda: with_patch("mla_dec_ws", True, lambda: attn(ql, c.list, c.slot, c.kr8[r], c.tr[r],
                                                                                 2, r, DEC, ws, BF, True)))
            same &= bitwise(pb, pp_) and bitwise(lb, lp)
        del c
    ok &= same
    print(f"[mla] P2017 kDec == base at M 1, 6, 24, 64 @8K (both ranks; bitwise, poisoned): {'OK' if same else 'FAIL'}")
    ok &= check_vspace(g)
    print(f"[mla] check2 {'OK' if ok else 'FAIL'}")
    return ok


def time_all():
    """the one ms table, rank 0 of the split, fp8 cache: decode / verify M 1, 6 (@128K), M 24 = 4 × 6 (@8K), M 64 =
    16 × 4 (@128K): absorb32, attn base / P2017 / FP8 Q/P, merge, vup32; prefill 4096 @128K: absorb64, attn base / P2016
    (bf16 Q / P), FP8 Q/P (P2028) / P2018 / P2018 + P2019, merge, vup32. L2-cold, median of 9; floor = max(bytes / 273 GB/s, FLOPs / 90 TFLOPS)"""
    g = torch.Generator(device="cuda").manual_seed(2)
    m = mod()
    kvb64, kvb32 = weights(g, HA), weights(g, H)
    ws = torch.zeros(m.ws_bytes(), dtype=torch.uint8, device="cuda")
    wuk = HA * 256 * 512 * 2
    print("[mla] rank 0 of the split, fp8 cache, bf16 partials; ms measured / floor (L2-cold, median of 9)")
    for name, M, nseq, ctx, kind in (("dec M 1", 1, 1, 131072, DEC), ("verify M 6", 6, 1, 131072, DEC),
                                     ("c=4 M 24 (4×6)", 24, 4, 8192, DEC), ("mid M 64 (16×4)", 64, 16, 131072, DEC),
                                     ("prefill 4096", 4096, 1, 131072, PF)):
        c = Case(M, ctx, nseq, g, 64 if kind == PF else None, store=False)
        pages = (ctx // 2) >> PS
        c.tr = [torch.stack([torch.randperm(pages, generator=g, device="cuda") for _ in range(nseq)]).int().contiguous()
                for _ in range(2)]
        c.kr8 = [fill_fp8_cache(pages << PS, g), None]
        ql = absorb(c.q, kvb64, kind)
        part = torch.empty(M, HA, LAT, dtype=BF, device="cuda")
        lse = torch.empty(M, HA, device="cuda")
        ol = torch.empty(M, H, LAT, dtype=BF, device="cuda")
        o = torch.empty(M, H * V, dtype=BF, device="cuda")
        q32 = torch.empty(M, H, LAT, dtype=BF, device="cuda")
        q64 = torch.empty(M, HA, LAT, dtype=BF, device="cuda")
        f_att = lambda: m.attn(ql, c.list[0], c.list[1], c.slot, c.kr8[0], c.tr[0], PS, 0, 2, 0, E, E, part, lse,  # noqa: E731
                               ws, kind)
        rows = c.rows(2, 0)
        keys = int((rows >= 0).sum())
        uniq = int(torch.unique(rows[rows >= 0]).numel())
        f_attn = floor_ms(uniq * RB8 + M * HA * LAT * 4, 4 * keys * HA * LAT)
        f_merge = floor_ms(M * H * LAT * 6, 0)
        f_vup = floor_ms(wuk // 2 + M * H * (LAT + V) * 2, 2 * M * H * LAT * V)
        cells = []
        def timed(fn, patch=None, on=False, qp16=True):
            def run():
                fn()
                return cold_ms(fn)
            r = (lambda: with_patch(patch, on, run)) if patch else run
            return bf16_qp(r) if qp16 else r()
        if kind == DEC:
            f_abs = floor_ms(wuk // 2 + M * H * (NOPE + LAT) * 2, 2 * M * H * NOPE * LAT)
            cells.append(("absorb32", timed(lambda: m.absorb(c.q, kvb32, q32, kind)), f_abs))
            cells.append(("attn", timed(f_att, "mla_dec_ws", False), f_attn))
            cells.append(("attn P2017", timed(f_att, "mla_dec_ws", True), f_attn))
            cells.append(("attn FP8", timed(f_att, qp16=False), max(floor_ms(uniq * RB8, 0), f_attn / 2 * 1.5)))
        else:
            t_abs = cold_ms(lambda: m.absorb(c.q, kvb64, q64, kind))
            cells.append(("absorb64", t_abs, floor_ms(wuk + M * HA * (NOPE + LAT) * 2, 2 * M * HA * NOPE * LAT)))
            for nm, on in (("attn base", False), ("attn P2016", True)):
                def run():
                    f_att()
                    return cold_ms(f_att)
                cells.append((nm, bf16_qp(lambda: with_patch("mla_pf_ws", on, run)), f_attn))
            f8 = max(floor_ms(uniq * RB8, 0), f_attn / 2 * 1.5)
            for nm, cpa, trim in (("attn FP8 P2028", False, False), ("attn FP8 P2018", True, False),
                                  ("attn FP8 P2018+P2019", True, True)):
                def run():
                    f_att()
                    return cold_ms(f_att)
                cells.append((nm, with_patch("mla_pf8_cpa", cpa, lambda: with_patch("mla_pf8_trim", trim, run)), f8))
        cells.append(("merge", cold_ms(lambda: m.merge(part[:, :H], lse[:, :H], part[:, H:], lse[:, H:], ol, E)), f_merge))
        cells.append(("vup32", timed(lambda: m.vup(ol, kvb32, o, kind)), f_vup))
        print(f"[mla] {name:<16} @{ctx >> 10}K  " + " · ".join(f"{a} {t:.3f}/{f:.3f}" for a, t, f in cells) +
              f"   (rank-0 rows {uniq}, keys {keys})")
        del c


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if what == "build":
        mod()
        print("[mla] build OK")
    elif what == "check":
        sys.exit(0 if check() and check2() else 1)
    elif what == "time":
        time_all()

    else:
        sys.exit(__doc__)
