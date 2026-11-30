#!/usr/bin/env python3
"""test_gemm.py — the format GEMMs (engine/src/kernels/gemm) on the GLM-5.3-Flash per-rank shapes (TP2), random weights
quantized the checkpoint's way (MXFP8 e4m3 · ue8m0 [1, 32]; FP8 block e4m3 · fp32 [128, 128]).
  python3 engine/tests/test_gemm.py [--build] [--no-time] [--only name,…] [--fmt a8,fp8b,w8a16]
MXFP8 layers run W8A8 (mxfp8_a8: the activation MXFP8 as upstream's _mxfp8_e4m3_quantize_torch, emulated below);
the W8A16 policy is kept and tested with --fmt w8a16.
Per shape (one run each, brief's scope):
  1. vs torch (fp32, TF32 off) of the official op: W8A16 x · dequant(W)ᵀ; W8A8 dequant(mxfp8(x)) · dequant(W)ᵀ; fp8b the
     official per-token-group activation quantization then Σ_g (q_x,g · q_w,gᵀ) · sa · sw — our activation
     quantizations bitwise the torch ones; outputs within the bound at M 1 (decode), 64 (mid), 4096 (prefill); the
     SwiGLU epilogue vs torch on our own h; its fused next quantization bitwise the torch one of our SwiGLU output
  2. dec kind: M = 128 (mid) rows == the same rows alone (M = 1) and == an M = 16 call (decode) — bitwise
  3. prefill kind: M = 4096 == rows [0, 1000) + [1000, 4096) as two calls — bitwise
  4. the patches (620–629) all on == all off, bitwise, at every point below
  5. ms per call (--time-fmt formats) at decode M 1, verify M 6 (weights cold), prefill M 4096: all off (before) →
     all on (after), and all on but one of the new patches (its marginal ms); the MXFP8 activation quantization launch
     at 4096 × 4096; vs floor = max(bytes / 273 GB/s, FLOPs / (90 TFLOPS bf16 MMA | 180 assumed for fp8 MMA))
FP8 block (P627 tiles, P628 producer-quantized activation; kEpiGluQ shapes stay on P621):
  6. every prefill tile config == the base (all patches off), bitwise, outputs poisoned, M 4096 and 1000, from bf16 x
     and from a given activation in a [q | qs] row layout (ldqs; dsa.o: V's 16 KiB rows); timed (--time-fmt fp8b): GEMM
     alone (activation given) at M 4096 / 2048 / 1024 for P621 / cfg 10 / cfg 12, and the act quant launch
  7. (--producers) the V-space merge's quantized rows (V's row layout, no bf16 V) == gemm_act_quant of its bf16 rows,
     bitwise, poisoned, M 4096 and 1000; its ms with bf16 V / with the quantized rows only"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--fmt", default="a8,fp8b", help="formats to run: a8 (MXFP8 W8A8), fp8b, w8a16 (MXFP8 W8A16)")
ap.add_argument("--time-fmt", default="a8", help="formats timed (the others: checks only)")
ap.add_argument("--producers", action="store_true", help="7: the P628 producer (V-space merge)")
ap.add_argument("--new", action="store_true", help="only 6 (+ 7 with --producers): checks 1–5 passed before and are "
                "untouched by P627 / P628 (their numbers: session-2 records)")
a = ap.parse_args()
m = ext.load("gemm", ["src/kernels/gemm/gemm.cu", "src/core/weights.cc", "src/model/patches.cc", "src/kernels/mla/mla.cu"],
           log=os.environ.get("G53_EXT_CACHE", "/tmp") + "/gemm-build.log")
if a.build:
    print("[gemm] build OK")
    sys.exit(0)

torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
MX, FB, A8 = 1, 2, 3
FMT_NAME = {MX: "mxfp8 w8a16", FB: "fp8b", A8: "mxfp8 w8a8"}
DEC, PF = 0, 1
BF16, F32, ADD, GLU, GLUQ = 0, 1, 2, 3, 4
E4 = torch.float8_e4m3fn

# GLM per-rank shapes: (name, fmt, parts as [(rows, glu)], k, epilogue). Multi-part rows = one call, one launch.
SHAPES = [
    ("kda.q+k+v", A8, [4096, 4096, 4096], 4096, BF16),
    ("kda.o", A8, [4096], 4096, BF16),
    ("dense.gate_up", A8, [12288], 4096, GLUQ),
    ("dense.down", A8, [4096], 6144, BF16),
    ("lm_head", A8, [77440], 4096, F32),
    ("kda.q+k+v", MX, [4096, 4096, 4096], 4096, BF16),
    ("kda.o", MX, [4096], 4096, BF16),
    ("dense.gate_up", MX, [12288], 4096, GLU),
    ("dense.down", MX, [4096], 6144, BF16),
    ("lm_head", MX, [77440], 4096, F32),
    ("dsa.q_a+kv_a", FB, [1536, 512], 4096, BF16),
    ("dsa.q_b", FB, [8192], 1536, BF16),
    ("dsa.o", FB, [4096], 8192, BF16),
    ("shared.gate_up", FB, [2048], 4096, GLUQ),
    ("shared.down", FB, [4096], 1024, BF16),
]


def quant_mx(w):
    """bf16 [n, k] → e4m3 bytes, ue8m0 [n, k/32] (scale 2^ceil(log2(amax/448))), exact dequant fp32"""
    n, k = w.shape
    g = w.float().view(n, k // 32, 32)
    am = g.abs().amax(-1).clamp(min=1e-30)
    e = torch.ceil(torch.log2(am / 448)).clamp(-127, 127)
    q = (g / torch.exp2(e)[..., None]).clamp(-448, 448).to(E4)
    s = (e + 127).to(torch.uint8)
    dq = q.float() * torch.exp2(e)[..., None]
    return q.view(n, k).view(torch.uint8), s, dq.view(n, k)


def quant_fb(w):
    """bf16 [n, k] → e4m3 bytes, fp32 [n/128, k/128] block scales (amax / 448: not powers of two), q fp32 values"""
    n, k = w.shape
    b = w.float().view(n // 128, 128, k // 128, 128)
    s = b.abs().amax((1, 3)) / 448
    q = (b / s[:, None, :, None]).clamp(-448, 448).to(E4)
    return q.view(n, k).view(torch.uint8), s.contiguous(), q.float().view(n, k)


def act_q_ref(x):
    """official per_token_group_quant_fp8 (use_ue8m0 = False): amax from eps, s = amax / 448, q = e4m3(clamp(x / s))"""
    M, k = x.shape
    g = x.float().view(M, k // 128, 128)
    am = g.abs().amax(-1).clamp(min=1e-10)
    s = am / torch.full_like(am, 448.0)  # a true division (tensor / scalar is a reciprocal multiply in torch)
    q = (g / s[..., None]).clamp(-448, 448).to(E4)
    return q.view(M, k), s


def mx_q_ref(x):
    """upstream vLLM _mxfp8_e4m3_quantize_torch (vllm/model_executor/layers/quantization/utils/mxfp8_utils.py @ 1b9e16f),
    its torch ops as written: (e4m3 bytes [M, k], ue8m0 [M, k/32])"""
    M, k = x.shape
    xb = x.to(torch.float32).view(M, k // 32, 32)
    amax = xb.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    sb = (torch.ceil(torch.log2(amax / torch.finfo(E4).max)) + 127.0).clamp(0, 254)
    q = (xb / torch.exp2(sb - 127.0).unsqueeze(-1)).view(M, k).to(E4)
    return q.view(torch.uint8), sb.to(torch.uint8)


def mx_dq(q, sb):
    M, k = q.shape
    return (q.view(E4).float().view(M, k // 32, 32) * torch.exp2(sb.float() - 127.0)[..., None]).view(M, k)


def swiglu_ref(hg, hu, lim=10.0):
    g = hg.float().clamp(max=lim)
    u = hu.float().clamp(-lim, lim)
    sl = (g / (1 + torch.exp(-g))).bfloat16().float()
    return (sl * (u + 0.0)).bfloat16()


def ulps(y, r):
    """max |y − r| in bf16 ulps of r (both bf16)"""
    r = r.float()
    ulp = 2.0 ** (torch.floor(torch.log2(r.abs().clamp(min=2.0 ** -126))) - 7)
    return ((y.float() - r).abs() / ulp).max().item()


def err(y, ref, A, f32):
    """max |y − ref| / (ulp_bf16(ref) + 2^-20 · Σ|x·w|) (fp32 outputs: / 2^-20 · Σ|x·w|) — pass ≤ 1"""
    tol = A * 2.0 ** -20
    if not f32:
        tol = tol + 2.0 ** (torch.floor(torch.log2(ref.abs().clamp(min=2.0 ** -126))) - 7)
    return ((y.float() - ref).abs() / tol).max().item()


def floor_ms(fmt, rows, k, M, out_bytes):
    """bytes: weights + scales + bf16 activation + output; FLOPs 2·M·n·k"""
    n = sum(rows)
    wb = n * k + (n * k // 32 if fmt == MX else (n // 128) * (k // 128) * 4)
    by = wb + M * k * 2 + out_bytes
    return max(by / 273e9, 2 * M * n * k / (90e12 if fmt == MX else 180e12)) * 1e3  # (fp8 MMA rate assumed 2× bf16)


class Shape:
    def __init__(self, name, fmt, rows, k, epi):
        self.name, self.fmt, self.rows, self.k, self.epi = name, fmt, rows, k, epi
        self.glu = 1 if epi in (GLU, GLUQ) else 0
        self.h, self.hp, self.wq = [], [], []  # hp: glu weights' plain twins (bf16 h for the SwiGLU checks)
        for n in rows:
            w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
            qb, sc, dq = quant_fb(w) if fmt == FB else quant_mx(w)
            qb, scl = qb.cpu(), [sc.cpu()]
            self.h.append(m.make(fmt, qb, scl, [n], self.glu, 0))
            if self.glu:
                self.hp.append(m.make(fmt, qb, scl, [n], 0, 0))
            self.wq.append(dq if fmt != FB else (dq, sc))
        self.epis = [epi] * len(rows)

    def ref(self, x):
        """per weight: the official op in fp32 before the epilogue (y) and Σ|x·w| (A)"""
        outs = []
        for i, n in enumerate(self.rows):
            if self.fmt in (MX, A8):
                xd = x.float() if self.fmt == MX else mx_dq(*mx_q_ref(x))
                y, A = xd @ self.wq[i].T, xd.abs() @ self.wq[i].abs().T
            else:
                qx, sa = act_q_ref(x)
                qw, sw = self.wq[i]
                y = torch.zeros(x.shape[0], n, device="cuda")
                A = torch.zeros_like(y)
                for gi in range(self.k // 128):
                    sl = slice(gi * 128, gi * 128 + 128)
                    sab = sa[:, gi, None] * sw[:, gi].repeat_interleave(128)[None, :n]
                    y += (qx[:, sl].float() @ qw[:, sl].T) * sab
                    A += (qx[:, sl].float().abs() @ qw[:, sl].abs().T) * sab
            outs.append((y, A))
        return outs

    def run(self, kind, x, M, epis=None):
        return m.run(kind, self.h, epis or self.epis, x, M)

    def plain(self, kind, x, M):  # bf16 h (glu shapes: the twins), else the shape's own epilogue
        if self.glu:
            return m.run(kind, self.hp, [BF16] * len(self.hp), x, M)
        return self.run(kind, x, M)


def check_ref(S, kind, M, x):
    ys = S.plain(kind, x, M)
    return max(err(y, r, A, S.epi == F32) for y, (r, A) in zip(ys, S.ref(x)))


def check_glu(S, kind, M, x):
    """the SwiGLU epilogue vs torch's SiluAndMulWithClamp on our own h: ulps"""
    h = S.plain(kind, x, M)[0]
    d = h.shape[1] // 2
    return ulps(S.run(kind, x, M, [GLU])[0], swiglu_ref(h[:, :d], h[:, d:]))


def bits_equal(a_, b_):
    return all(torch.equal(u.view(torch.uint8) if u.dtype != torch.uint8 else u,
                           v.view(torch.uint8) if v.dtype != torch.uint8 else v) for u, v in zip(a_, b_))


only = set(a.only.split(",")) - {""}
FMTS = {"a8": A8, "fp8b": FB, "w8a16": MX}
want = {FMTS[f] for f in a.fmt.split(",") if f}
timed = {FMTS[f] for f in a.time_fmt.split(",") if f}

# this family's patches (patches.def 620–629): checks 1–3 run with all of them on; 4 compares on vs off bitwise; the
# ms are taken both ways (before = all off = the base, after = all on)
MINE = ["gemm_pf_mx", "gemm_pf_fb", "gemm_gluq_dec", "gemm_pf_mx2", "gemm_pf_fb2"]
# the new patches' marginal ms (all on but this one) at the points of their kind
DROP = {DEC: [], PF: ["gemm_pf_fb2"]}


def set_mine(on):
    for p_ in MINE:
        m.set_patch(p_, on)


POINTS = ((DEC, 1, True), (DEC, 6, True), (PF, 4096, False))


def row_layout(q, qs, rb):
    """the producers' layout: a row [q (k bytes) | qs (k/128 fp32) | pad] of rb bytes → (buffer, qs view, ldqs words)"""
    M, k = q.shape
    buf = torch.full((M, rb), 0xFF, dtype=torch.uint8, device="cuda")
    buf[:, :k] = q
    buf[:, k:k + k // 32] = qs.contiguous().view(torch.uint8)
    return buf, buf[:, k:], rb // 4


FB_CFGS = (9, 10, 12)  # P621, P627 cfg 10, cfg 12 (kEpiGluQ shapes: P621's cfg 8 stays — not here)


def fb_variants(S, X, timed_):
    """6.: every FP8-block prefill tile config == the base, poisoned; ms of the GEMM alone"""
    rb = 2 * S.k if S.name == "dsa.o" else S.k + S.k // 32  # dsa.o: V's 16 KiB rows; else XQ's
    ok = True
    for M in (4096, 1000):
        xx = X[:M].contiguous()
        q, qs = m.act_quant(xx, FB)
        buf, qv, ldqs = row_layout(q, qs, rb)
        set_mine(False)
        base = S.run(PF, xx, M)
        for c in FB_CFGS:
            set_mine(True)
            old = m.test_pf_cfg(c)
            y1 = m.run(PF, S.h, S.epis, xx, M, poison=True)
            y2 = m.run(PF, S.h, S.epis, xx, M, q=buf, qs=qv, poison=True, ldqs=ldqs)
            m.test_pf_cfg(old)
            ok = ok and bits_equal(y1, base) and bits_equal(y2, base)
    line = f"        P627 tiles {'/'.join(map(str, FB_CFGS))} == base (poisoned, M 4096 / 1000, x and [q | qs] rows): " \
           + ("yes" if ok else "NO")
    if timed_:
        set_mine(True)
        parts = []
        for M in (4096, 2048, 1024):
            xx = X[:M].contiguous()
            q, qs = m.act_quant(xx, FB)
            ms = []
            for c in FB_CFGS:
                old = m.test_pf_cfg(c)
                ms.append(m.bench(PF, S.h, S.epis, xx, M, a.iters, False, q=q, qs=qs))
                m.test_pf_cfg(old)
            aq = m.bench_aq(xx, FB, a.iters)
            fl = floor_ms(FB, S.rows, S.k, M, 0)
            parts.append(f"M {M}: " + " / ".join(f"{v:.4f}" for v in ms) + f" ms (floor {fl:.4f}: "
                         + " / ".join(f"{v / fl:.2f}" for v in ms) + f"×) + act quant {aq:.4f}")
            FB_MS.append((S.name, M, ms, aq, fl))
        line += "\n        GEMM alone, cfg " + "/".join(map(str, FB_CFGS)) + ": " + " · ".join(parts)
    return ok, line


FB_MS = []
rows_out = []
fails = 0
for name, fmt, rows, k, epi in SHAPES:
    if (only and name not in only) or fmt not in want:
        continue
    set_mine(True)
    S = Shape(name, fmt, rows, k, epi)
    info = [m.info(h) for h in S.h]
    X = (torch.randn(4096, k, device="cuda")).bfloat16()
    notes = []
    if a.new:
        if fmt == FB and epi != GLUQ:
            f6, line = fb_variants(S, X, fmt in timed and not a.no_time)
            fails += not f6
            print(f"[gemm] {'OK ' if f6 else 'FAIL'} {name:15s} fp8b n {'+'.join(map(str, rows))} k {k}\n{line}")
        for h in S.h + S.hp:
            m.release(h)
        del S
        torch.cuda.empty_cache()
        continue
    # 1. vs torch per regime
    e1 = check_ref(S, DEC, 1, X[:1].contiguous())
    e64 = check_ref(S, DEC, 64, X[:64].contiguous())
    e4k = check_ref(S, PF, 4096, X)
    ok1 = all(e <= 1.0 for e in (e1, e64, e4k))
    if S.glu:
        gu = max(check_glu(S, DEC, 64, X[:64].contiguous()), check_glu(S, PF, 4096, X))
        ok1 = ok1 and gu <= 1.0
        notes.append(f"SwiGLU vs torch on our h {gu:.0f} ulp")
    if fmt in (FB, A8):  # our activation quantization == the official one, bitwise
        q, s = m.act_quant(X, fmt)
        qr, sr = act_q_ref(X) if fmt == FB else mx_q_ref(X)
        aq = torch.equal(q, qr.view(torch.uint8)) and torch.equal(s, sr)
        ok1 = ok1 and aq
        notes.append("act quant " + ("bitwise" if aq else "DIFFERS"))
    if epi == GLUQ:  # the fused SwiGLU + quantization == the official quantization of the SwiGLU output, bitwise
        for kind, M in ((DEC, 64), (PF, 4096)):
            xx = X[:M].contiguous()
            yq = S.run(kind, xx, M)
            yg = S.run(kind, xx, M, [GLU])
            qr, sr = act_q_ref(yg[0]) if fmt == FB else mx_q_ref(yg[0])
            gq = torch.equal(yq[0], qr.view(torch.uint8)) and torch.equal(yq[1], sr)
            ok1 = ok1 and gq
            notes.append(f"{'dec' if kind == DEC else 'pf'} GluQ " + ("bitwise" if gq else "DIFFERS"))
    # 2. dec kind: batched == alone
    yb = S.run(DEC, X[:128].contiguous(), 128)
    y16 = S.run(DEC, X[:16].contiguous(), 16)
    ok2 = bits_equal([t[:16] for t in yb], y16)
    for r in (0, 37, 127):
        y1 = S.run(DEC, X[r:r + 1].contiguous(), 1)
        ok2 = ok2 and bits_equal([t[r:r + 1] for t in yb], y1)
    # 3. prefill: chunk invariance
    yp = S.run(PF, X, 4096)
    ya = S.run(PF, X[:1000].contiguous(), 1000)
    yc = S.run(PF, X[1000:].contiguous(), 3096)
    ok3 = bits_equal([t[:1000] for t in yp], ya) and bits_equal([t[1000:] for t in yp], yc)
    # 4. the patches (all on) == the base (all off), bitwise, at every point
    ok4 = True
    for kind, M, _ in POINTS:
        xx = X[:M].contiguous()
        set_mine(False)
        yb_ = S.run(kind, xx, M)
        set_mine(True)
        ok4 = ok4 and bits_equal(S.run(kind, xx, M), yb_)
    ok = ok1 and ok2 and ok3 and ok4
    fails += not ok
    print(f"[gemm] {'OK ' if ok else 'FAIL'} {name:15s} {FMT_NAME[fmt]:11s} n {'+'.join(map(str, rows))} "
          f"k {k} split {'/'.join(str(i[4]) for i in info)} · ref err {e1:.2f} / {e64:.2f} / {e4k:.2f} (M 1 / 64 / 4096; ≤ 1)"
          f" · batched == alone {'yes' if ok2 else 'NO'} · chunks {'yes' if ok3 else 'NO'}"
          f" · patches == base {'yes' if ok4 else 'NO'}"
          + (" · " + ", ".join(notes) if notes else ""))
    if not a.no_time and fmt in timed:
        ob = {F32: 4 * sum(rows), GLU: sum(rows), GLUQ: sum(rows) // 2}.get(epi, 2 * sum(rows))  # bytes a row
        t = []
        for kind, M, cold in POINTS:
            xx = X[:M].contiguous()
            set_mine(False)
            ms0 = m.bench(kind, S.h, S.epis, xx, M, a.iters, cold)
            set_mine(True)
            p_on = m.path(kind, S.h[0], M, epi)
            ms = m.bench(kind, S.h, S.epis, xx, M, a.iters, cold)
            drop = []
            for d in DROP[kind]:
                m.set_patch(d, False)
                p_d = m.path(kind, S.h[0], M, epi)
                if p_d != p_on:
                    drop.append((d, m.bench(kind, S.h, S.epis, xx, M, a.iters, cold)))
                m.set_patch(d, True)
            fl = floor_ms(fmt, rows, k, M, M * ob)
            t.append((M, ms0, ms, fl, p_on, drop))
        rows_out.append((f"{name} ({FMT_NAME[fmt]})", t))
        print("        " + " · ".join(f"M {M}: {ms0:.4f} → {ms:.4f} ms (floor {fl:.4f}, {ms0 / fl:.2f} → {ms / fl:.2f}×) "
                                      f"[{p}]" + "".join(f" −{d} {v:.4f}" for d, v in dr)
                                      for M, ms0, ms, fl, p, dr in t))
    if fmt == FB and epi != GLUQ:
        f6, line = fb_variants(S, X, fmt in timed and not a.no_time)
        fails += not f6
        print(line)
    for h in S.h + S.hp:
        m.release(h)
    del S
    torch.cuda.empty_cache()

if rows_out:
    print("[gemm] ms per call before → after (× floor), per rank")
    print(f"  {'shape':26s} " + " ".join(f"{h:>22s}" for h in ("M 1", "M 6", "M 4096")))
    for name, t in rows_out:
        print(f"  {name:26s} " + " ".join(f"{ms0:7.4f}→{ms:7.4f} {ms / fl:4.2f}×" for _, ms0, ms, fl, _, _ in t))
if not a.no_time and A8 in timed:  # the MXFP8 activation quantization launch (prefill: before every bf16-input GEMM)
    xq = torch.randn(4096, 4096, device="cuda").bfloat16()
    aq = m.bench_aq(xq, A8, a.iters)
    print(f"[gemm] act quant mxfp8 4096 × 4096: {aq:.4f} ms (bytes floor {(4096 * 4096 * 3 + 4096 * 128) / 273e9 * 1e3:.4f})")
if FB_MS:
    print("[gemm] FP8 block, GEMM alone (activation given) ms: P621 → P627 a / b (× floor) · act quant launch")
    for name, M, ms, aq, fl in FB_MS:
        print(f"  {name:15s} M {M:5d}  {ms[0]:7.4f} → {ms[1]:7.4f} / {ms[2]:7.4f}  ({ms[0] / fl:4.2f} → {ms[1] / fl:4.2f} / "
              f"{ms[2] / fl:4.2f}×)  quant {aq:.4f}")


def producers():
    """7.: the P628 producer's quantized rows == gemm_act_quant of its bf16 rows (poisoned); ms"""
    ok = True
    VW = 8192
    for M in (4096, 1000):
        p0 = torch.randn(M, VW, device="cuda").bfloat16()
        p1 = torch.randn(M, VW, device="cuda").bfloat16()
        l0 = torch.randn(M, 64, device="cuda") * 4
        l1 = torch.randn(M, 64, device="cuda") * 4
        l1[0, 3] = float("-inf")
        l0[0, 3] = float("-inf")
        V = torch.full((M, VW), float("nan"), device="cuda").bfloat16()
        m.merge_v(p0, l0, p1, l1, o=V)
        buf = torch.full((M, 2 * VW), 0xFF, dtype=torch.uint8, device="cuda")
        m.merge_v(p0, l0, p1, l1, q=buf, qs=buf[:, VW:], ldqs=2 * VW // 4)
        qr, sr = m.act_quant(V, FB)
        qok = torch.equal(buf[:, :VW], qr) and torch.equal(buf[:, VW:VW + VW // 32].contiguous().view(torch.float32), sr)
        ok = ok and qok
        print(f"[gemm] P628 V-space merge M {M}: q / qs (V's rows, no bf16 V) == act_quant(V) {'yes' if qok else 'NO'}")
    if not a.no_time:
        M = 4096
        p0 = torch.randn(M, VW, device="cuda").bfloat16()
        p1 = torch.randn(M, VW, device="cuda").bfloat16()
        l0 = torch.randn(M, 64, device="cuda")
        l1 = torch.randn(M, 64, device="cuda")
        V = torch.empty(M, VW, device="cuda", dtype=torch.bfloat16)
        bufv = torch.empty((M, 2 * VW), dtype=torch.uint8, device="cuda")
        t0 = m.bench_merge(p0, l0, p1, l1, o=V, iters=a.iters)
        t1 = m.bench_merge(p0, l0, p1, l1, q=bufv, qs=bufv[:, VW:], ldqs=2 * VW // 4, iters=a.iters)
        aq = m.bench_aq(V, FB, a.iters)
        print(f"[gemm] ms M {M}: V-space merge (bf16 V) {t0:.4f} → q only {t1:.4f} ({t1 - t0:+.4f}) vs act quant 4096 × 8192 {aq:.4f}")
    return ok


if a.producers:
    fails += not producers()
print(f"[gemm] {'all OK' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
