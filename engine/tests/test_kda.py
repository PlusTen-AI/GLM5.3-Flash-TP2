#!/usr/bin/env python3
"""KDA core (src/kernels/kda): synthetic weights and inputs (no checkpoint), torch fp32 forms of the official math.

  python3 engine/tests/test_kda.py [check|perf|all|ws]

check: (1) correctness — dec rows vs the torch recurrence (upstream fused_recurrent_kda order), verify + pending commit == plain dec
           (bitwise), prefill vs the torch chunk mirror (FlashKDA / b12x rounding points) and vs the fp32 recurrence;
           P660 / P661 / P662 (warp-specialized prefill, V 1 / V 2 / V 3) == the base prefill kernel bitwise (5
           sequences incl. partial / short tiles);
       (2) batch invariance — verify of 16 sequences × 4 rows with 2 pending rows each == each sequence alone (bitwise);
       (3) prefill chunk split 1024 + 3072 == one call of 4096 (bitwise), and (4) snapshot after 1024 → restore → the
           same 3072 rows again == the first time (bitwise).
perf:  µs per call (CUDA graph of ≤ 10 back-to-back calls, states cycled from DRAM) vs the floor (bytes / 273 GB/s,
       FLOPs / 90 TFLOPS as tools/floor.py): verify B 1 × 6, B 4 × 6 and B 16 × 4 rows (4 pending each), prefill T 4096
       (base kernel, P661 V 2, P662 V 3).
ws:    the warp-specialized run: (1)'s P660 / P661 / P662 == base check, (3) and (4) on the default variant, perf.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

H, D, P, QKV = 32, 128, 4096, 12288
BF = torch.bfloat16
LB, LOG2E, EPS_N, EPS_L2 = -5.0, 1.4426950408889634, 1e-5, 1e-6
SB = H * D * D * 4  # S bytes in a blob
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
_m = None


def mod():
    global _m
    if _m is None:
        _m = ext.load("kda", ["src/kernels/kda/kda.cu", "src/core/weights.cc", "src/model/patches.cc"],
                      log=os.path.join(ext.CACHE, "kda-build.log"))
    return _m


class Wt:
    def __init__(self, gen):
        r = lambda *s, sc=1.0: torch.randn(*s, generator=gen, device=dev) * sc  # noqa: E731
        self.conv = (r(QKV, 4, sc=0.5)).to(BF).float()          # checkpoint bf16 → fp32
        self.A_log = torch.rand(H, generator=gen, device=dev) * 2.5  # exp(A_log) in 1 … 12
        self.dt = r(P, sc=0.5)
        self.norm = (1 + r(D, sc=0.1)).to(BF)
        self.expA = torch.exp(self.A_log.cpu()).to(dev)
        mod().set_weights(self.conv, self.A_log, self.dt, self.norm)


def inputs(gen, M):
    r = lambda *s, sc=1.0: (torch.randn(*s, generator=gen, device=dev) * sc).to(BF)  # noqa: E731
    return r(M, QKV, sc=0.8), r(M, H, sc=1.5), r(M, P, sc=2.0), r(M, P)


def blobs(n):
    return torch.zeros(n, mod().state_bytes(), dtype=torch.uint8, device=dev)


def S_of(bl, i):
    return bl[i, :SB].view(torch.float32).view(H, D, D)


def conv_of(bl, i):
    return bl[i, SB:].view(BF).view(3, QKV)


def rand_state(bl, i, gen):
    S_of(bl, i).copy_(torch.randn(H, D, D, generator=gen, device=dev) * 0.05)
    conv_of(bl, i).copy_((torch.randn(3, QKV, generator=gen, device=dev) * 0.8).to(BF))


def err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item(), (a - b).abs().max().item()


def same(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


# ---- torch forms of the official math -------------------------------------------------------------------------------
def _pre(w, qkv, beta, g, conv0):
    """conv + silu (bf16 out), l2norm (fp32), log-decay, β — shared by both references."""
    T = qkv.shape[0]
    x = torch.cat([conv0, qkv], 0).float()
    acc = x[0:T] * w.conv[:, 0]
    for j in range(1, 4):
        acc = acc + x[j:j + T] * w.conv[:, j]
    y = (acc / (1 + torch.exp(-acc))).to(BF).float()
    q, k, v = (y[:, i * P:(i + 1) * P].view(T, H, D) for i in range(3))
    qn = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + EPS_L2)
    kn = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + EPS_L2)
    a = LB * torch.sigmoid(w.expA[None, :, None] * (g.float().view(T, H, D) + w.dt.view(H, D)))
    return qn, kn, v, a, torch.sigmoid(beta.float()), torch.cat([conv0, qkv], 0)[-3:]


def _norm(w, o, z):
    T = o.shape[0]
    of = o.float()
    r = torch.rsqrt((of * of).mean(-1, keepdim=True) + EPS_N)
    return (of * r * w.norm.float() * torch.sigmoid(z.float().view(T, H, D))).to(BF).view(T, P)


def ref_rec(w, qkv, beta, g, z, S0, conv0):
    """fp32 recurrence (upstream fused_recurrent_kda order): → core, S, conv"""
    qn, kn, v, a, bet, conv1 = _pre(w, qkv, beta, g, conv0)
    q = qn * D ** -0.5
    S = S0.clone()
    o = []
    for t in range(qkv.shape[0]):
        S = S * torch.exp(a[t])[:, None, :]
        d = (v[t] - (S @ kn[t][..., None])[..., 0]) * bet[t][:, None]
        S = S + d[..., None] * kn[t][:, None, :]
        o.append((S @ q[t][..., None])[..., 0])
    return _norm(w, torch.stack(o).to(BF), z), S, conv1


def _neumann(L):
    eye = torch.eye(16, device=dev)
    inv, pw = eye - L, L
    for _ in range(3):
        pw = pw @ pw
        inv = inv + inv @ pw
    return inv


def ref_mirror(w, qkv, beta, g, z, S0, conv0):
    """chunk-16 form with the FlashKDA / b12x rounding points (prefill_kda_chunk_mirror, default policy)"""
    bfr = lambda x: x.to(BF).float()  # noqa: E731
    qn, kn, v, a, bet, conv1 = _pre(w, qkv, beta, g, conv0)
    g2 = a * LOG2E
    T = qkv.shape[0]
    S = S0.clone()
    o = torch.empty(T, H, D, dtype=BF, device=dev)
    for c0 in range(0, T, 16):
        n = min(16, T - c0)
        pad = lambda x: torch.cat([x[c0:c0 + n], torch.zeros(16 - n, *x.shape[1:], device=dev)], 0)  # noqa: E731
        gt, qt, kt, vt, bt = pad(g2), pad(qn), pad(kn), pad(v), pad(bet)
        cum = torch.empty_like(gt)
        run = torch.zeros_like(gt[0])
        for t in range(16):
            run = run + gt[t]
            cum[t] = run
        lam, lami, lamc, lamr = torch.exp2(cum), torch.exp2(-cum), torch.exp2(cum[15]), torch.exp2(cum[15][None] - cum)
        qd, kd, kinv, kr = bfr(qt * lam * D ** -0.5), bfr(kt * lam), bfr(kt * lami), bfr(kt * lamr)
        qd, kd, kinv, kr, vt = (x.transpose(0, 1) for x in (qd, kd, kinv, kr, vt))  # [H, 16, D]
        bt = bt.transpose(0, 1)
        low = torch.tril(torch.ones(16, 16, dtype=torch.bool, device=dev), -1)
        L = torch.where(low, bt[:, :, None] * (kd @ kinv.transpose(-1, -2)), torch.zeros(1, device=dev))
        inv = bfr(_neumann(L))
        mqk = bfr(torch.where(torch.tril(torch.ones(16, 16, dtype=torch.bool, device=dev)), qd @ kinv.transpose(-1, -2),
                              torch.zeros(1, device=dev)))
        sh = bfr(S)
        vp = bfr((vt - kd @ sh.transpose(-1, -2)) * bt[:, :, None])
        u = bfr(inv @ vp)
        out = qd @ sh.transpose(-1, -2) + mqk @ u
        S = S * lamc[:, None, :] + u.transpose(-1, -2) @ kr
        o[c0:c0 + n] = out.transpose(0, 1)[:n].to(BF)
    return _norm(w, o, z), S, conv1


# ---- kernel calls ---------------------------------------------------------------------------------------------------
def run(kind, x, bl, slots, starts):
    qkv, beta, g, z = x
    core = torch.empty(qkv.shape[0], P, dtype=BF, device=dev)
    mod().run(kind, qkv, beta, g, z, bl, slots, starts, core)
    return core


def verify(x, bl, rec, slots, new, old, npend, starts):
    qkv, beta, g, z = x
    core = torch.empty(qkv.shape[0], P, dtype=BF, device=dev)
    mod().verify(qkv, beta, g, z, bl, rec, slots, new, old, npend, starts, core)
    return core


def sl(x, a, b):
    return tuple(t[a:b] for t in x)


def report(name, ok, detail):
    print(f"[kda] {name}: {'OK' if ok else 'FAIL'} · {detail}", flush=True)
    return ok


# ---- checks ---------------------------------------------------------------------------------------------------------
def check_correct(gen, w):
    ok = True
    # dec: 2 sequences (5 and 3 rows) from random states vs the recurrence
    x = inputs(gen, 8)
    bl = blobs(2)
    for i in range(2):
        rand_state(bl, i, gen)
    S0, c0 = [S_of(bl, i).clone() for i in range(2)], [conv_of(bl, i).clone() for i in range(2)]
    core = run(0, x, bl, [0, 1], [0, 5, 8])
    worst = [0.0, 0.0]
    for i, (a, b) in enumerate(((0, 5), (5, 8))):
        rc, rS, rconv = ref_rec(w, *sl(x, a, b), S0[i], c0[i])
        e1, e2 = err(core[a:b], rc)[0], err(S_of(bl, i), rS)[0]
        worst = [max(worst[0], e1), max(worst[1], e2)]
        ok &= same(conv_of(bl, i), rconv)
    ok &= report("dec vs torch recurrence", worst[0] < 4e-3 and worst[1] < 1e-4,
                 f"core rel-l2 {worst[0]:.2e} · S rel-l2 {worst[1]:.2e} (bounds 4e-3, 1e-4) · conv state exact")
    # verify (records) + pending commit == plain dec: round 1 rows x1 (keep 3 | 2), round 2 rows x2 with them pending
    x1, x2 = inputs(gen, 8), inputs(gen, 6)
    blp, blv = blobs(2), blobs(2)
    for i in range(2):
        rand_state(blp, i, gen)
    blv.copy_(blp)
    rec = torch.zeros(4, mod().rec_bytes(), dtype=torch.uint8, device=dev)
    keep = [3, 2]
    cv1 = verify(x1, blv, rec, [0, 1], [0, 1], [0, 1], [0, 0], [0, 5, 8])
    cp1 = run(0, sl(x1, 0, 3), blp, [0], [0, 3])  # plain on the kept rows
    cp1b = run(0, sl(x1, 5, 7), blp, [1], [0, 2])
    cv2 = verify(x2, blv, rec, [0, 1], [2, 3], [0, 1], keep, [0, 3, 6])
    cp2 = run(0, x2, blp, [0, 1], [0, 3, 6])
    mod().commit(blv, rec, [0, 1], [2, 3], [3, 3])
    s_ok = same(cv1[0:3], cp1) and same(cv1[5:7], cp1b) and same(cv2, cp2)
    # after round 2 + commit of all its rows, blv must equal blp after its plain round 2
    s_ok &= all(same(S_of(blv, i), S_of(blp, i)) and same(conv_of(blv, i), conv_of(blp, i)) for i in range(2))
    ok &= report("verify + pending commit == plain dec", s_ok, "core rows, S, conv state bitwise (2 rounds, keep 3 | 2)")
    # prefill: 300 rows (18 tiles + 12) from a random state vs the chunk mirror and the fp32 recurrence
    x = inputs(gen, 300)
    bl = blobs(1)
    rand_state(bl, 0, gen)
    S0, c0 = S_of(bl, 0).clone(), conv_of(bl, 0).clone()
    core = run(1, x, bl, [0], [0, 300])
    mc, mS, mconv = ref_mirror(w, *x, S0, c0)
    rc, rS, _ = ref_rec(w, *x, S0, c0)
    em, eS, er, erS = err(core, mc)[0], err(S_of(bl, 0), mS)[0], err(core, rc)[0], err(S_of(bl, 0), rS)[0]
    ok &= report("prefill vs torch chunk mirror", em < 1e-2 and eS < 2e-3 and same(conv_of(bl, 0), mconv),
                 f"core rel-l2 {em:.2e} · S {eS:.2e} (bounds 1e-2, 2e-3) · vs fp32 recurrence: core {er:.2e} · S {erS:.2e}")
    return ok


def check_ws(gen, w):
    """P660 V 1, P661 V 2 and P662 V 3 == the base prefill kernel: core, o (pre-norm), S, conv state bitwise"""
    lens = [2, 300, 17, 33, 1]
    starts = [0]
    for n in lens:
        starts.append(starts[-1] + n)
    x = inputs(gen, starts[-1])
    bl = blobs(len(lens))
    for i in range(len(lens)):
        rand_state(bl, i, gen)
    bl0 = bl.clone()
    outs = []
    for ws, ws2, ws3 in ((False, False, False), (True, False, False), (True, True, False), (True, True, True)):
        mod().set_patch("kda_pf_ws", ws)
        mod().set_patch("kda_pf_ws2", ws2)
        mod().set_patch("kda_pf_ws3", ws3)
        b2 = bl0.clone()
        qkv, beta, g, z = x
        core = torch.empty(qkv.shape[0], P, dtype=BF, device=dev)
        o = torch.empty_like(core)
        mod().run(1, qkv, beta, g, z, b2, list(range(len(lens))), starts, core, o)
        outs.append((core, o, b2))
    defaults()
    ok = True
    for name, out in (("P660 V 1", outs[1]), ("P661 V 2", outs[2]), ("P662 V 3", outs[3])):
        ok &= report(f"{name} == base prefill", all(same(a, b) for a, b in zip(outs[0], out)),
                     f"sequences {lens}: core, o, S, conv state bitwise")
    return ok


def defaults():
    mod().set_patch("kda_pf_ws", True)
    mod().set_patch("kda_pf_ws2", True)
    mod().set_patch("kda_pf_ws3", True)


def check_batch(gen, w):
    B, T, NP = 16, 4, 2
    x0, x = inputs(gen, B * T), inputs(gen, B * T)
    starts = [b * T for b in range(B + 1)]
    bl = blobs(B)
    for i in range(B):
        rand_state(bl, i, gen)
    rec = torch.zeros(2 * B, mod().rec_bytes(), dtype=torch.uint8, device=dev)
    verify(x0, bl, rec, list(range(B)), list(range(B)), list(range(B)), [0] * B, starts)  # pending records
    bl1, rec1 = bl.clone(), rec.clone()
    core = verify(x, bl, rec, list(range(B)), [B + b for b in range(B)], list(range(B)), [NP] * B, starts)
    ok = True
    for b in range(B):
        c1 = verify(sl(x, b * T, (b + 1) * T), bl1, rec1, [b], [B + b], [b], [NP], [0, T])
        ok &= same(c1, core[b * T:(b + 1) * T])
    ok &= same(bl1, bl) and same(rec1, rec)
    return report("batch invariance (verify)", ok, f"{B} seqs × {T} rows, {NP} pending: core, S, conv, records bitwise")


def check_split(gen, w):
    x = inputs(gen, 4096)
    bl = blobs(3)
    rand_state(bl, 0, gen)
    bl[1].copy_(bl[0])
    full = run(1, x, bl, [0], [0, 4096])
    a = run(1, sl(x, 0, 1024), bl, [1], [0, 1024])
    mod().copy_states(bl, [2], bl, [1])  # snapshot after 1024 rows
    b = run(1, sl(x, 1024, 4096), bl, [1], [0, 3072])
    split = same(torch.cat([a, b]), full) and same(bl[1], bl[0])
    ok = report("prefill chunk split", split, "1024 + 3072 == 4096: core, S, conv bitwise")
    after = bl[1].clone()
    mod().copy_states(bl, [1], bl, [2])  # restore
    b2 = run(1, sl(x, 1024, 4096), bl, [1], [0, 3072])
    return ok & report("snapshot → restore", same(b2, b) and same(bl[1], after),
                       "restore at 1024, the same 3072 rows: core, S, conv bitwise")


# ---- perf -----------------------------------------------------------------------------------------------------------
BW, TF = 273e9, 90e12


def floor_dec(B, T, npend):
    st = 2 * SB + 2 * 3 * QKV * 2                        # S + conv state read + write
    rec = (npend + T) * (3 * P * 4 + QKV * 2)           # pending record read, new record write
    rows = T * (QKV * 2 + 2 * P * 2 + H * 2 + P * 2)    # inputs + core
    return B * (st + rec + rows) / BW * 1e6


def floor_pre(T):
    by = T * (QKV * 2 + 2 * P * 2 + H * 2 + P * 2) + 2 * SB
    fl = T / 16 * H * 2 * (3 * 16 * D * D + 2 * 16 * 16 * D + 2 * 16 * 16 * D)
    return max(by / BW, fl / TF) * 1e6


def perf(gen, w):
    rows = []
    for name, args, fl, ws in (("verify B 1 × 6 rows (4 pending)", (0, 1, 6, 4, 34, 10), floor_dec(1, 6, 4), None),
                               ("verify B 4 × 6 rows (4 pending)", (0, 4, 6, 4, 9, 10), floor_dec(4, 6, 4), None),
                               ("verify B 16 × 4 rows (4 pending)", (0, 16, 4, 4, 4, 10), floor_dec(16, 4, 4), None),
                               ("prefill T 4096 (1 seq), base", (1, 1, 4096, -1, 1, 10), floor_pre(4096), (0, 0, 0)),
                               ("prefill T 4096 (1 seq), P661 V 2", (1, 1, 4096, -1, 1, 10), floor_pre(4096), (1, 1, 0)),
                               ("prefill T 4096 (1 seq), P662 V 3", (1, 1, 4096, -1, 1, 10), floor_pre(4096), (1, 1, 1))):
        if ws is not None:
            mod().set_patch("kda_pf_ws", bool(ws[0]))
            mod().set_patch("kda_pf_ws2", bool(ws[1]))
            mod().set_patch("kda_pf_ws3", bool(ws[2]))
        us = mod().bench(*args)
        rows.append((name, us, fl))
        print(f"[kda] {name}: {us:8.1f} µs · floor {fl:7.1f} µs · ×{us / fl:.2f}", flush=True)
    defaults()
    return rows


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    gen = torch.Generator(device=dev)
    gen.manual_seed(5)
    w = Wt(gen)
    defaults()
    ok = True
    if what in ("check", "all"):
        ok &= check_correct(gen, w)
        ok &= check_ws(gen, w)
        ok &= check_batch(gen, w)
        ok &= check_split(gen, w)
    if what in ("perf", "all"):
        perf(gen, w)
    if what == "ws":
        ok &= check_ws(gen, w)
        ok &= check_split(gen, w)
        perf(gen, w)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
