#!/usr/bin/env python3
"""test_mhc.py — mHC (kernels/mhc, arithmetic in mhc.h) on synthetic mixers (b12x make_inputs scales; fn bf16 as in
the checkpoint).
  python3 engine/tests/test_mhc.py [--skip-time]
1. official op (torch fp32, no TF32: vLLM mhc_post_torch / mhc_pre_torch + big_fuse's fused RMSNorm rule, b12x's
   layer-0 pre as upstream's hc_expand + full-fn pre, hc_contract + rms_norm) vs the kernels at M = 5: post + pre (dec rule: mixer on the unrounded
   r; prefill rule: on bf16 R'), layer-0 pre, pre on a stored R, head (+ final norm)
2. dec / mid batch invariance, two launches (P650 off) and one (P650 mhc_dec1 on): M = 128 batched (workspace
   poisoned with NaN first) == the base (one CTA a row) == rows alone (M = 1) == a 64-, 24- and 6-row batch, bitwise
   (R', post, comb, inp), for post + pre, layer-0 pre, pre; post + pre through the row-range entry as 37 + 91 rows
3. prefill: M = 4096 post + pre and layer-0 pre in one call (base path, and the default P651 + P652) == the base ==
   the row-range entry on rows 0 … 999 then 1000 … 4095 of the same buffers (absolute workspace rows / tickets), bitwise
4. µs per call vs floor (bytes): post + pre dec M = 1 / 6 / 24 (c = 4: 4 × 6) / 64, P650 off / on (mixers in turn, more
   fn than L2, back to back); prefill M = 4096, base path / P651 + P652"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip-time", action="store_true")
ap.add_argument("--skip-prefill", action="store_true")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
m = ext.load("mhc", ["src/kernels/mhc/mhc.cu", "src/core/weights.cc", "src/model/patches.cc"], log="/tmp/mhc-build.log")
m.reserve(16384)
sms, l2, smem_sm, smem_blk = m.device()
print(f"[device] {sms} SMs · L2 {l2 >> 20} MB · smem {smem_sm >> 10} KB/SM, {smem_blk >> 10} KB/block")
H, S, D = 4096, 4, 16384
RMS_EPS, NORM_EPS, HC_EPS, ITERS = 1e-5, 1e-5, 1e-6, 20
dev = "cuda"
fails = []


def check(ok, what):
    print(f"[mhc] {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def mixer(seed, broadcast=False):
    g = torch.Generator().manual_seed(seed)
    fn = (torch.randn(24, D, generator=g) / 64).bfloat16()
    base = torch.randn(24, generator=g) / 5
    scale = torch.randn(3, generator=g) / 3
    nw = (1.0 + 0.2 * torch.randn(H, generator=g)).bfloat16()
    h = m.upload(fn, base, scale, nw, broadcast)
    return h, dict(fn=fn.float().to(dev), base=base.to(dev), scale=scale.to(dev), nw=nw.to(dev))


def inputs(M, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    col = torch.exp(torch.randn(H, device=dev, generator=g) * 0.5)
    R = (torch.randn(M, S, H, device=dev, generator=g) * col / 3).bfloat16().reshape(M, D)
    out = (torch.randn(M, H, device=dev, generator=g) / 4).bfloat16()
    post = torch.sigmoid(torch.randn(M, S, device=dev, generator=g)) * 2
    c = torch.softmax(torch.randn(M, S, S, device=dev, generator=g), -1) + HC_EPS
    for _ in range(ITERS):
        c = c / (c.sum(-2, keepdim=True) + HC_EPS)
        c = c / (c.sum(-1, keepdim=True) + HC_EPS)
    return out, R, post.float().contiguous(), c.reshape(M, 16).float().contiguous()


# ---- the official op in torch (fp32) ---------------------------------------------------------------------------------
def ref_coeffs(mixes, P):
    sc, b = P["scale"], P["base"]
    pre = torch.sigmoid(mixes[:, :4] * sc[0] + b[:4]) + HC_EPS
    post = torch.sigmoid(mixes[:, 4:8] * sc[1] + b[4:8]) * 2.0
    comb = torch.softmax(mixes[:, 8:].view(-1, 4, 4) * sc[2] + b[8:].view(1, 4, 4), dim=-1) + HC_EPS
    comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
    return pre, post, comb.reshape(-1, 16)


def ref_collapse(pre, Rs, P):  # Rs [M, 4, H] bf16 stored; big_fuse with norm: Σol² unrounded, bf16(ol)·rs·w
    ol = (pre[:, :, None] * Rs.float()).sum(1)
    rs = torch.rsqrt(ol.square().sum(-1, keepdim=True) / H + NORM_EPS)
    return (ol.bfloat16().float() * rs * P["nw"].float()).bfloat16()


def ref(what, P, out, R, post, comb, prefill=False):
    M = R.shape[0]
    if what == 1:  # mhc_post_torch, then the pre on r (dec) / bf16 R' (prefill)
        r = torch.einsum("tij,tih->tjh", comb.view(M, 4, 4), R.view(M, 4, H).float()) + post[:, :, None] * out.float()[:, None, :]
        Rs = r.bfloat16()
        x = (Rs.float() if prefill else r).reshape(M, D)
        mixes = (x @ P["fn"].t()) * torch.rsqrt(x.square().sum(-1, keepdim=True) / D + RMS_EPS)
    elif what == 2:  # upstream: hc_expand (R = [e, e, e, e]), then the ordinary pre with the full fn
        Rs = out[:, None, :].expand(M, 4, H)
        x = Rs.float().reshape(M, D)
        mixes = (x @ P["fn"].t()) * torch.rsqrt(x.square().sum(-1, keepdim=True) / D + RMS_EPS)
    else:
        Rs = R.view(M, 4, H)
        x = Rs.float().reshape(M, D)
        mixes = (x @ P["fn"].t()) * torch.rsqrt(x.square().sum(-1, keepdim=True) / D + RMS_EPS)
    pre, po, co = ref_coeffs(mixes, P)
    return Rs.reshape(M, D), po, co, ref_collapse(pre, Rs, P)


def ulp_diff(x, y):  # bf16 → max |Δ| in bf16 ulps (same-sign ordering), fraction of differing elements
    xi, yi = x.view(torch.int16).int(), y.view(torch.int16).int()
    xi = torch.where(xi < 0, -32768 - xi, xi)
    yi = torch.where(yi < 0, -32768 - yi, yi)
    d = (xi - yi).abs()
    return int(d.max()), float((d > 0).float().mean())


def rel(x, y):
    return float(((x - y).abs() / y.abs().clamp_min(1e-30)).max())


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32),
                                              y.view(torch.int16 if y.dtype == torch.bfloat16 else torch.int32))


def run(what, kind, h, out, R, post, comb):
    return m.run(what, kind, h, out, R, post, comb)


mixers = [mixer(s) for s in range(2)]
h0, P0 = mixer(100, broadcast=True)

# ---- 1. official op vs kernels (M = 5) -------------------------------------------------------------------------------
out, R, post, comb = inputs(5, 1)
cases = [(1, 0, "post + pre (dec rule)", mixers[0]), (1, 1, "post + pre (prefill rule)", mixers[0]),
         (2, 0, "layer-0 pre", (h0, P0)), (0, 0, "pre on a stored R", mixers[1])]
for what, kind, name, (h, P) in cases:
    got = run(what, kind, h, out, R, post, comb)
    exp = ref(what, P, out, R, post, comb, prefill=bool(kind))
    du_r, fr_r = ulp_diff(got[0], exp[0])
    du_i, fr_i = ulp_diff(got[3], exp[3])
    rp, rc = rel(got[1], exp[1]), rel(got[2], exp[2])
    print(f"[mhc] {name}: R' ≤{du_r} ulp ({fr_r:.1e} differ) · post rel {rp:.1e} · comb rel {rc:.1e} · "
          f"inp ≤{du_i} ulp ({fr_i:.1e} differ)")
    check(du_r <= 1 and fr_r < 1e-3 and rp < 1e-4 and rc < 1e-4 and du_i <= 2 and fr_i < 2e-2, f"torch op: {name}")
nwf = (1.0 + 0.2 * torch.randn(H, device=dev)).bfloat16()
for norm in (None, nwf):
    hh, Rp = m.head(out, R, post, comb, nwf if norm is not None else torch.empty(0, device=dev))
    r = torch.einsum("tij,tih->tjh", comb.view(5, 4, 4), R.view(5, 4, H).float()) + post[:, :, None] * out.float()[:, None, :]
    Rs = r.bfloat16()
    e = Rs.mean(dim=1)  # hc_contract on bf16
    if norm is not None:
        x = e.float()
        e = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS)).bfloat16() * norm  # vLLM rms_norm
    du, fr = ulp_diff(hh, e)
    dr, frr = ulp_diff(Rp, Rs.reshape(5, D))
    print(f"[mhc] head{' + norm' if norm is not None else ''}: h ≤{du} ulp ({fr:.1e} differ) · R' ≤{dr} ulp ({frr:.1e})")
    check(du <= 1 and fr < 1e-2 and dr <= 1, f"torch op: head{' + norm' if norm is not None else ''}")

# ---- 2. dec / mid batch invariance ----------------------------------------------------------------------------------
out, R, post, comb = inputs(128, 2)
for what, name, (h, _) in ((1, "post + pre", mixers[0]), (2, "layer-0 pre", (h0, P0)), (0, "pre", mixers[1])):
    m.force_base(True)
    bas = run(what, 0, h, out, R, post, comb)
    m.force_base(False)
    for dec1 in (False, True):
        m.set_patch("mhc_dec1", dec1)
        m.poison()
        big = run(what, 0, h, out, R, post, comb)
        ok = all(same(x, y) for x, y in zip(big, bas))
        ok64 = all(same(x, y[:n]) for n in (64, 24, 6) for x, y in zip(run(what, 0, h, out[:n], R[:n], post[:n], comb[:n]), big))
        ok1 = True
        for row in (0, 37, 127):
            one = run(what, 0, h, out[row:row + 1], R[row:row + 1], post[row:row + 1], comb[row:row + 1])
            ok1 &= all(same(x, y[row:row + 1]) for x, y in zip(one, big))
        okr = what != 1 or all(same(x, y) for x, y in zip(m.run_rows(1, 0, h, out, R, post, comb, [0, 37, 37, 91]), big))
        finite = all(bool(torch.isfinite(t.float()).all()) for t in big)
        check(ok and ok64 and ok1 and okr and finite,
              f"dec {name}, P650 {'on ' if dec1 else 'off'}: M 128 (poisoned ws) == base {ok} · == 64 / 24 / 6-row {ok64} · "
              f"== rows alone {ok1} · rows entry 37 + 91 {okr}")
m.set_patch("mhc_dec1", False)

# ---- 3. prefill: one call == base == row ranges ------------------------------------------------------------------------
PF = [("base path", False), ("P651 + P652", True)]


def pf_set(on):
    m.set_patch("mhc_pf_tw", on), m.set_patch("mhc_pf_discard", on)


out, R, post, comb = inputs(4096, 3)
for what, name, (h, _) in () if a.skip_prefill else ((1, "post + pre", mixers[0]), (2, "layer-0 pre", (h0, P0))):
    m.force_base(True)
    bas = run(what, 1, h, out, R, post, comb)
    m.force_base(False)
    for vname, on in PF:
        pf_set(on)
        m.poison()
        full = run(what, 1, h, out, R, post, comb)
        parts = m.run_rows(what, 1, h, out, R, post, comb, [0, 1000, 1000, 3096])
        okb = all(same(x, y) for x, y in zip(full, bas))
        okc = all(same(x, y) for x, y in zip(parts, full))
        check(okb and okc, f"prefill {name} ({vname}): M 4096 == base {okb} · == row ranges 0 … 999, 1000 … 4095 {okc}")
pf_set(False)

# ---- 4. µs per post + pre call vs floor ----------------------------------------------------------------------------------
if not a.skip_time:
    BW = 273e3  # B/µs (GB10 LPDDR5X peak, tools/floor.py --bw)
    FN = 24 * D * 2
    nmix = max(4, -(-2 * l2 // FN))  # fn of the rotation ≥ 2 × L2 (cold), as one layer after another in a step
    hs = [mixer(1000 + i)[0] for i in range(nmix)]
    print(f"[time] post + pre, {nmix} mixers in turn (fn {nmix * FN / 2**20:.1f} MB), back to back, median of 9")
    for M in (1, 6, 24, 64):  # decode · verify · c = 4 verify (4 × 6) · mid
        out, R, post, comb = inputs(M, 4)
        floor = (FN + M * (2 * D * 2 + 2 * H * 2 + 2 * 80)) / BW
        t = []
        for dec1 in (False, True):
            m.set_patch("mhc_dec1", dec1)
            t.append(statistics.median(m.bench(1, 0, hs, out, R, post, comb, 9)))
        m.set_patch("mhc_dec1", False)
        print(f"[time] dec M {M:3d}: {t[0]:6.2f} µs · P650 {t[1]:6.2f} µs · floor {floor:5.2f} µs")
    M = 4096
    out, R, post, comb = inputs(M, 4)
    floor = (FN + M * (2 * D * 2 + 2 * H * 2 + 2 * 80)) / BW
    for vname, on in PF:
        pf_set(on)
        us = statistics.median(m.bench(1, 1, hs[:4], out, R, post, comb, 9))
        print(f"[time] prefill M {M} {vname:12s}: {us:9.2f} µs · floor {floor:8.2f} µs (×{us / floor:.2f})")
    pf_set(False)

print(f"[mhc] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
