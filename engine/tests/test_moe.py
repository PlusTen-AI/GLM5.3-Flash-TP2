#!/usr/bin/env python3
"""MoE family (engine/src/kernels/moe/) on synthetic NVFP4 experts in the checkpoint's layout (288 experts, this rank's
1024-row slices; e4m3 scales with zero / subnormal bytes mixed in; distinct gate / up / down globals, some experts
scaled so the SwiGLU clamp at 10 fires), per-expert input scales reduced as upstream (FlashInfer path: the max over
experts for gate/up and for down), random bf16 rows and router. Decoder format fmt_nvfp4_a4 (W4A4) unless noted.

  ref     M = 64 (kDec): router logits vs fp32 x·Wrᵀ; routing vs the official formula on the kernel's logits; out vs a
          torch emulation of the official op (quantized x / h, e2m1·e4m3 products in fp32, α = weight_scale_2 ·
          input_scale, bf16 g / u / h / y, FP32 router weights, bf16(routed + shared)) — in bf16 ulps of the term scale
  batch   kDec M = 64 == each row alone (M = 1), bitwise
  chunk   kPrefill M = 4096 == two calls of 2048 rows, bitwise; and its first 64 rows == the kDec call
  patch   P1200: experts packed with compressed scales == expanded scales, bitwise (kDec M 1 / 6 / 24 / 64, kPrefill
          4096 / 8192, with shared); each runtime patch (P2707, P2602, P2708) on == off, bitwise, on the regimes it changes
  ms      decode M = 1, mid M = 6 / 24 / 64, prefill M = 4096 / 8192 (median of 5 calls, L2 flushed): base (P2707, P1200,
          P2602, P2708 off, expanded scales) · the regime's patches on (decode: P1200; prefill: P2707 + P2602 + P1200, then
          + P2708 = all on; and the down + combine stage alone, before → after P2708) vs the floor: bytes = distinct
          experts × the expert block (expanded / compressed) + router 2,359,296 at 273 GB/s; FLOPs = 2·M·8·(2·1024·4096
          + 4096·1024) at the FP4 mma.sync rate (402 TFLOPS, measured on GB10) + router at 101 (bf16); floor = max; kDec: µs to the plan
  a16     P4004 moe_dec_a16 (kind kDecA16: the W4A4 experts read as W4A16, NVIDIA's recipe for decode rows), one run:
          ref — M = 64 vs a torch emulation of the recipe's op (x bf16, e2m1·e4m3 exact, fp32 sums × weight_scale_2, bf16
          g / u / h / y, the kernel's combine) in bf16 ulps of the term scale, ids / w == the A4 call's; exact — experts
          whose sums are exact in any order (gate/up scales 0.75 / 1 / 1.5 (+ zeros), x in halves ≤ 2, one nonzero down
          code a row; real down scales) at M = 64: every output bitwise the emulation; batch — M 64 == rows alone, M 200
          (two passes) == its pieces, routing + experts (P2609) == the whole launch at M 1 … 64, compressed (P1200) ==
          expanded scales; ms — kDec A4 → kDecA16 at M 1 / 6 / 12 / 24 (P2609 on as served; 5 alternating blocks of 9
          calls, L2 flushed, medians)
usage: python3 engine/tests/test_moe.py [ref batch chunk patch | patch:<name> | ms | ms:<M,…> [new] | a16]
  (new: the prefill points' newest patch off → on only, everything else on)"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

E, H, I, K = 288, 4096, 1024, 8
EXPERT_B, ROUTER_B = 7_077_888, 2_359_296
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False


# this family's patches (patches.def 610–619): name, step kind, M checked
PATCHES = [("moe_pf_t128", 1, (4096, 8192)), ("moe_pf_router2", 1, (4096, 8192)), ("moe_pf_hg", 1, (4096, 8192)),
           ("moe_route_first", 0, (1, 3, 6, 12, 24, 64))]


def synth(seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"

    def codes(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev, generator=g)

    def scales(*shape):  # e4m3 bytes like the checkpoint's: a row centre 0x30 … 0x40 ± a few codes (σ 2.2), 0.3 %
        # zero / subnormal (0x00 … 0x07), 0.2 % far above the row (+18 … +30) — exceptions of P1200's 16-code windows
        cen = torch.randint(0x30, 0x41, shape[:-1] + (1,), device=dev, generator=g).float()
        v = (cen + torch.round(torch.randn(shape, device=dev, generator=g) * 2.2)).clamp(0, 0x7E)
        u = torch.rand(shape, device=dev, generator=g)
        v = torch.where(u < 0.003, torch.randint(0, 8, shape, device=dev, generator=g).float(), v)
        v = torch.where((u >= 0.003) & (u < 0.005), (cen + torch.randint(18, 31, shape, device=dev, generator=g)).clamp(max=0x7E), v)
        return v.to(torch.uint8)

    W = dict(gate=codes(E, I, H // 2), up=codes(E, I, H // 2), down=codes(E, H, I // 2),
             gate_s=scales(E, I, H // 16), up_s=scales(E, I, H // 16), down_s=scales(E, H, I // 16))
    # super-chunks with many exceptions (P1200 escapes them whole): gate pair 3 k16 blocks 56…63 of expert 5, down pair 2
    # blocks 8…15 of expert 9 — random bytes
    W["gate_s"][5, 48:64, 56:64] = torch.randint(0, 0x7F, (16, 8), dtype=torch.uint8, device=dev, generator=g)
    W["down_s"][9, 64:96, 8:16] = torch.randint(0, 0x7F, (32, 8), dtype=torch.uint8, device=dev, generator=g)
    glob = torch.empty(E, 3).uniform_(0.002, 0.004)
    glob[::9, 0] *= 12  # every 9th expert: gate ×12 → g beyond the swiglu limit
    glob[::7, 1] *= 6
    W["glob"] = glob
    W["router"] = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    W["bias"] = torch.randn(E, device=dev, generator=g) * 0.01
    # per-expert input scales like the checkpoint's (gate == up); the kernel reduces them as upstream on GB10
    # (FlashInfer CUTLASS): one max each for gate/up and for down — the reference uses those maxes
    a1e = torch.empty(E).uniform_(0.0012, 0.002)
    W["in13"] = torch.stack([a1e, a1e], 1)
    W["in2"] = torch.empty(E).uniform_(0.01, 0.037)
    W["a1"] = float(a1e.max())
    W["a2"] = torch.full((E,), float(W["in2"].max()), device=dev)
    return W


def make(m, W, fmt):
    h = m.alloc(fmt)
    m.pack(h, W["gate"], W["gate_s"], W["up"], W["up_s"], W["down"], W["down_s"], W["glob"], W["router"], W["bias"])
    if fmt == 1:
        m.set_input_scales(h, W["in13"], W["in2"])
    return h


def deq_w(codes, sc):
    """[R, C/2] u8 codes + [R, C/16] e4m3 → fp32 [R, C] = e2m1 · s (exact)"""
    lut = FP4.to(codes.device)
    v = torch.stack([lut[(codes & 15).long()], lut[(codes >> 4).long()]], -1).reshape(codes.shape[0], -1)
    return v * sc.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)


def ref_quant(x, gs):
    """upstream vLLM ref_nvfp4_quant (nvfp4_emulation_utils.py) on fp32 rows: e2m1 values [R, C] (fp32) and the e4m3
    block scales [R, C/16] (uint8); gs = 1 / input_scale (fp32)"""
    R, C = x.shape
    xb = x.float().reshape(R, C // 16, 16)
    gs = torch.tensor(gs, dtype=torch.float32, device=x.device)
    vmax = xb.abs().amax(-1, keepdim=True)
    sc = gs * (vmax * (1.0 / 6.0))
    sc = torch.clamp(sc, max=448, min=-448).to(torch.float8_e4m3fn)
    scf = sc.float()
    rgs = 1.0 / gs
    os_ = torch.where(scf == 0, torch.zeros_like(scf), 1.0 / (scf * rgs))
    y = torch.clamp(xb * os_, -6.0, 6.0).reshape(R, C)
    a = y.abs()
    q = torch.zeros_like(a)
    for lo, hi, v, incl in ((0.25, 0.75, 0.5, (False, False)), (0.75, 1.25, 1.0, (True, True)),
                            (1.25, 1.75, 1.5, (False, False)), (1.75, 2.5, 2.0, (True, True)),
                            (2.5, 3.5, 3.0, (False, False)), (3.5, 5.0, 4.0, (True, True))):
        m = ((a >= lo) if incl[0] else (a > lo)) & ((a <= hi) if incl[1] else (a < hi))
        q = torch.where(m, torch.full_like(a, v), q)
    q = torch.where(a > 5.0, torch.full_like(a, 6.0), q) * torch.sign(y)
    return q, sc.reshape(R, C // 16).view(torch.uint8)


def bf(t):
    return t.to(torch.bfloat16).float()


def ref_route(logits, bias):
    s = torch.sigmoid(logits)
    c = s + bias
    ids = torch.sort(c, dim=1, descending=True, stable=True).indices[:, :K]
    sv = torch.gather(s, 1, ids)
    tot = torch.zeros(sv.shape[0], device=sv.device)
    for k in range(K):
        tot = tot + sv[:, k]
    return ids.int(), sv * (2.5 / torch.where(tot > 0, tot, torch.ones_like(tot)))[:, None], c


def ref_out_a4(W, x, ids, w, shared):
    """official op, W4A4: x and h quantized (ref_quant), products e2m1·e4m3 exact, sums fp32, out = acc · α"""
    M = x.shape[0]
    a1 = torch.tensor(W["a1"], dtype=torch.float32)
    xq, xs = ref_quant(x.float(), 1.0 / a1.item())  # gs1 = 1 / input_scale (main's gs1)
    xv = xq * xs.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    y = torch.zeros(M, K, H, device=x.device)
    gl = W["glob"]
    for e in torch.unique(ids).tolist():
        rr, kk = (ids == e).nonzero(as_tuple=True)
        a2 = W["a2"][e].float().cpu()
        ag, au, ad = [float(torch.tensor(gl[e, i]) * s) for i, s in ((0, a1), (1, a1), (2, a2))]
        g = bf((xv[rr] @ deq_w(W["gate"][e], W["gate_s"][e]).T) * ag)
        u = bf((xv[rr] @ deq_w(W["up"][e], W["up_s"][e]).T) * au)
        g = torch.clamp(g, max=10.0)
        u = torch.clamp(u, -10.0, 10.0)
        h = bf(g / (1 + torch.exp(-g)) * u)
        hq, hs = ref_quant(h, 1.0 / float(a2))
        hv = hq * hs.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
        y[rr, kk] = bf((hv @ deq_w(W["down"][e], W["down_s"][e]).T) * ad)
    acc = torch.zeros(M, H, device=x.device)
    mag = torch.zeros(M, H, device=x.device)
    for k in range(K):
        acc = acc + w[:, k:k + 1] * y[:, k]
        mag = mag + (w[:, k:k + 1] * y[:, k]).abs()
    routed = bf(acc)
    return bf(routed + shared.float()), mag + shared.float().abs()


def ref_out_a16(W, x, ids, w, shared):
    """NVIDIA's recipe for decode rows (b12x W4A16): x bf16 as is, e2m1·e4m3 exact, fp32 sums × weight_scale_2, bf16 g / u,
    h = bf16(silu(min(g, 10)) · clamp(u, ±10)), y = bf16(sum × gs_d); combine as the kernel: s = fma(w_k, y_k, s) over
    the row's experts in id order (fp32, emulated in fp64 then rounded each step), bf16(bf16(s) + shared)"""
    M = x.shape[0]
    xv = x.float()
    y = torch.zeros(M, K, H, device=x.device)
    gl = W["glob"]
    for e in torch.unique(ids).tolist():
        rr, kk = (ids == e).nonzero(as_tuple=True)
        g = bf((xv[rr] @ deq_w(W["gate"][e], W["gate_s"][e]).T) * float(gl[e, 0]))
        u = bf((xv[rr] @ deq_w(W["up"][e], W["up_s"][e]).T) * float(gl[e, 1]))
        g = torch.clamp(g, max=10.0)
        u = torch.clamp(u, -10.0, 10.0)
        h = bf(g / (1 + torch.exp(-g)) * u)
        y[rr, kk] = bf((h @ deq_w(W["down"][e], W["down_s"][e]).T) * float(gl[e, 2]))
    order = torch.argsort(ids.long(), dim=1)
    ar = torch.arange(M, device=x.device)
    s = torch.zeros(M, H, device=x.device)
    mag = torch.zeros(M, H, device=x.device)
    for k in range(K):
        o = order[:, k]
        wk, yk = w[ar, o].unsqueeze(1), y[ar, o]
        s = (wk.double() * yk.double() + s.double()).float()
        mag = mag + (wk * yk).abs()
    return bf(bf(s) + shared.float()), mag + shared.float().abs()


def synth_exact(W0, seed=3):
    """experts whose fp32 sums are exact in any order: gate / up scales 0x34 / 0x38 / 0x3C (0.75, 1, 1.5; 0.3 % zero
    bytes), any codes — with x in halves ≤ 2 every gate/up sum is a multiple of 1/16 below 2^17; down: one nonzero code a
    row (at a random k), the real-like down scales of W0 (subnormal / zero / escaped bytes included); router, globals and
    input scales of W0"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    W = dict(W0)

    def sc3(*shape):
        v = torch.tensor([0x34, 0x38, 0x3C], dtype=torch.uint8, device=dev)[
            torch.randint(0, 3, shape, device=dev, generator=g)]
        return torch.where(torch.rand(shape, device=dev, generator=g) < 0.003, torch.zeros_like(v), v)

    W["gate"] = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=dev, generator=g)
    W["up"] = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=dev, generator=g)
    W["gate_s"], W["up_s"] = sc3(E, I, H // 16), sc3(E, I, H // 16)
    k = torch.randint(0, I, (E, H), device=dev, generator=g)
    code = torch.tensor([1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15], dtype=torch.int64, device=dev)[
        torch.randint(0, 14, (E, H), device=dev, generator=g)]
    down = torch.zeros(E, H, I // 2, dtype=torch.uint8, device=dev)
    down.scatter_(2, (k // 2).unsqueeze(-1), (code << (4 * (k % 2))).to(torch.uint8).unsqueeze(-1))
    W["down"] = down
    return W


def ulps(a, b, mag):
    """|a − b| in bf16 ulps of the term scale mag = Σ_k |w_k y_k| + |shared|"""
    ulp = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2.0 ** -120))) - 7)
    return (a - b).abs() / ulp


def time_ms(m, h, sc, kind, x, iters=5):
    """median ms of single calls (events), a 128 MB read between calls"""
    fl = torch.empty(32 << 20, device="cuda")
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for i in range(iters + 1):
        fl.sum()
        a.record()
        m.forward(h, sc, kind, x)
        b.record()
        b.synchronize()
        if i:
            ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def floor_ms(M, nd, expert_b=EXPERT_B):
    """bytes = distinct experts' blocks + router at 273 GB/s; FLOPs = experts at the FP4 mma.sync rate (402 TFLOPS
    measured, test_moe probe) + router at the bf16 rate (101); floor = max"""
    byt = nd * expert_b + ROUTER_B
    fb = byt / 273e9 * 1e3
    ff = (2 * M * K * (2 * I * H + H * I) / 402e12 + 2 * M * E * H / 101e12) * 1e3
    return max(fb, ff), "bytes" if fb >= ff else "FLOPs"


def main(parts):
    m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log="/tmp/moe-build.log")
    print("[moe] built", flush=True)
    W = synth()
    h4 = make(m, W, 1)
    sc = m.scratch(8192)
    torch.cuda.synchronize()
    g = torch.Generator(device="cuda").manual_seed(7)
    x8 = torch.randn(8192, H, device="cuda", generator=g).to(torch.bfloat16)
    x = x8[:4096].contiguous()
    x64 = x[:64].contiguous()
    shared = (torch.randn(64, H, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    gs1 = 1.0 / torch.tensor(W["a1"], dtype=torch.float32).item()
    ok_all = True
    out64, ids64, w64 = m.forward(h4, sc, 0, x64, shared)
    lg64 = m.logits(sc, 64).clone()
    nd64 = m.distinct(sc)

    if "ref" in parts:
        lref = x64.float() @ W["router"].float().T
        lerr = ((lg64 - lref).abs().max() / lref.abs().max()).item()
        rid, rw, c = ref_route(lg64, W["bias"])
        same_ids = (rid == ids64).all(1)
        cs = torch.sort(c, 1, descending=True).values
        tie = (cs[:, K - 1] - cs[:, K]).abs() < 1e-6
        idsok = bool((same_ids | tie).all())
        werr = ((w64 - rw).abs().max()).item()
        o, mag = ref_out_a4(W, x64, ids64, w64, shared)
        u = ulps(out64.float(), o, mag)
        q999 = torch.quantile(u.flatten(), 0.999).item()
        exact = (u == 0).float().mean().item()
        rel = ((out64.float() - o).norm() / o.norm()).item()
        ok = lerr < 1e-5 and idsok and werr < 1e-5 and q999 <= 2.0 and u.max().item() <= 8
        ok_all &= ok
        print(f"[ref] {'OK' if ok else 'FAIL'} M 64: logits rel err {lerr:.1e} · ids {int(same_ids.sum())}/64 rows · "
              f"w max err {werr:.1e} · out vs the official op's emulation: {100 * exact:.2f} % bit-equal, 99.9 % within "
              f"{q999:.2f} ulp, max {u.max().item():.2f} ulp of the term scale, rel L2 err {rel:.1e} · distinct {nd64}")

    if "batch" in parts:
        bad = 0
        for i in range(64):
            o1, i1, _ = m.forward(h4, sc, 0, x64[i:i + 1].contiguous(), shared[i:i + 1].contiguous())
            bad += int(not torch.equal(o1, out64[i:i + 1]) or not torch.equal(i1, ids64[i:i + 1]))
        ok = bad == 0
        ok_all &= ok
        print(f"[batch] {'OK' if ok else 'FAIL'} kDec M 64 == rows alone: {64 - bad}/64 rows bitwise")

    if "chunk" in parts:
        oa, ia, _ = m.forward(h4, sc, 1, x)
        ob1, _, _ = m.forward(h4, sc, 1, x[:2048].contiguous())
        ob2, _, _ = m.forward(h4, sc, 1, x[2048:].contiguous())
        ok1 = torch.equal(oa, torch.cat([ob1, ob2]))
        od, idd, _ = m.forward(h4, sc, 0, x64)
        ok2 = torch.equal(oa[:64], od) and torch.equal(ia[:64], idd)
        nbad = int((oa[:64] != od).any(1).sum())
        ok = ok1 and ok2
        ok_all &= ok
        print(f"[chunk] {'OK' if ok else 'FAIL'} kPrefill 4096 == 2048 + 2048: {ok1} · kPrefill rows 0…63 == kDec: "
              f"{ok2} ({nbad} rows differ)")

    if "probe" in parts:
        r = [m.probe_rate(i) for i in range(5)]
        print(f"[probe] mma.sync rates: mxf4nvf4 m16n8k64 {r[0]:.0f} TFLOPS · bf16 m16n8k16 {r[1]:.0f} TFLOPS · L2 "
              f"read-modify-write 4 / 8 / 16 MiB: {r[2]:.0f} / {r[3]:.0f} / {r[4]:.0f} GB/s", flush=True)

    hx = None
    if (("patch" in parts or any(p_.startswith("patch:moe_scale4") for p_ in parts)) or
            (any(p_.startswith("ms") for p_ in parts) and "new" not in parts)):  # the expanded-scale experts (P1200 off at alloc), for the base side
        m.set_patch("moe_scale4", False)
        hx = make(m, W, 1)
        m.set_patch("moe_scale4", True)
    sh8 = (torch.randn(8192, H, device="cuda", generator=g) * 0.1).to(torch.bfloat16)

    only_p = [p_[6:] for p_ in parts if p_.startswith("patch:")]  # patch:<name> = that patch's check only
    if "patch" in parts or only_p:  # this family's patches: on == off (the base), bitwise, on the regimes they change
        if not only_p or "moe_scale4" in only_p:  # P1200 (a load-time layout): expanded (hx) vs compressed (h4) scales
            bx_, (bc, esc) = m.bytes(hx)[0], m.bytes(h4)
            bad = []
            for kind, M in ((0, 1), (0, 6), (0, 24), (0, 64), (1, 4096), (1, 8192)):
                xx, ss = x8[:M].contiguous(), sh8[:M].contiguous()
                o0, _, _ = m.forward(hx, sc, kind, xx, ss)
                o1, _, _ = m.forward(h4, sc, kind, xx, ss)
                if not torch.equal(o0, o1):
                    bad.append(f"{'dec' if kind == 0 else 'pf'} M {M}: {int((o0 != o1).any(1).sum())} rows differ")
            ok = not bad
            ok_all &= ok
            print(f"[patch] {'OK' if ok else 'FAIL'} moe_scale4 compressed == expanded scales bitwise at kDec M 1, 6, 24, 64 · "
                  f"kPrefill 4096, 8192 · experts {bx_ / 2**30:.3f} → {bc / 2**30:.3f} GiB ({int(esc)} escaped super-chunks)"
                  + (" · " + "; ".join(bad) if bad else ""))
        for name, kind, Ms in PATCHES:
            if only_p and name not in only_p:
                continue
            bad = []
            for M in Ms:
                xx, ss = x8[:M].contiguous(), sh8[:M].contiguous()
                m.set_patch(name, False)
                o0, i0, _ = m.forward(h4, sc, kind, xx, ss, True)  # outputs poisoned (NaN) before the call
                m.set_patch(name, True)
                o1, i1, _ = m.forward(h4, sc, kind, xx, ss, True)
                if not (torch.equal(o0, o1) and torch.equal(i0, i1)):
                    bad.append(f"M {M}: {int((o0 != o1).any(1).sum())} rows differ")
            ok = not bad
            ok_all &= ok
            print(f"[patch] {'OK' if ok else 'FAIL'} {name} on == off bitwise at M {', '.join(map(str, Ms))}"
                  + (" · " + "; ".join(bad) if bad else ""))
        torch.cuda.synchronize()

    if "route" in parts:  # P2609 moe_route_first: the kDec launch whole (off) vs routing + experts (on), ms of the call
        import statistics                                         # alone (L2 flushed; 5 alternating blocks of 9 calls)
        was = m.patch_on("moe_route_first")
        for M in (1, 3, 6, 12, 24):
            xx = x8[:M].contiguous()
            t = {False: [], True: []}
            for _ in range(5):
                for on in (False, True):
                    m.set_patch("moe_route_first", on)
                    t[on].append(m.time_ms(h4, sc, 0, xx, 9))
            m.set_patch("moe_route_first", False)
            m.forward(h4, sc, 0, xx)
            ph = m.phases(sc)
            nd = m.distinct(sc)
            a_, b_ = statistics.median(t[False]), statistics.median(t[True])
            print(f"[route] kDec M {M} ({nd} experts): whole {a_:.4f} [{min(t[False]):.4f} … {max(t[False]):.4f}] → "
                  f"routing + experts {b_:.4f} [{min(t[True]):.4f} … {max(t[True]):.4f}] ms ({(b_ / a_ - 1) * 100:+.2f} %) · "
                  f"the whole launch's phases, µs from its start: logits {ph[0]:.1f} · tail start {ph[1]:.1f} · tail "
                  f"item 0 routed {ph[2]:.1f} · tails done {ph[3]:.1f} · plan ready {ph[4]:.1f} · last gate/up item "
                  f"{ph[5]:.1f} · last warp out {ph[6]:.1f}", flush=True)
        m.set_patch("moe_route_first", was)

    if "a16" in parts:  # P4004 moe_dec_a16: kind 2 = kDecA16 (P2609 on as served unless switched below)
        import statistics
        KA16 = 2
        if hx is None:
            m.set_patch("moe_scale4", False)
            hx = make(m, W, 1)
            m.set_patch("moe_scale4", True)
        # ref: the recipe's op on the realistic experts
        o16, i16, w16 = m.forward(h4, sc, KA16, x64, shared)
        same_route = torch.equal(i16, ids64) and torch.equal(w16, w64)
        o, mag = ref_out_a16(W, x64, i16, w16, shared)
        u = ulps(o16.float(), o, mag)
        q999 = torch.quantile(u.flatten(), 0.999).item()
        exact = (u == 0).float().mean().item()
        rel = ((o16.float() - o).norm() / o.norm()).item()
        rel4 = ((out64.float() - o).norm() / o.norm()).item()
        ok = same_route and q999 <= 2.0 and u.max().item() <= 8
        ok_all &= ok
        print(f"[a16] {'OK' if ok else 'FAIL'} ref M 64: ids / w == the A4 call's {same_route} · out vs the recipe's op "
              f"(W4A16): {100 * exact:.2f} % bit-equal, 99.9 % within {q999:.2f} ulp, max {u.max().item():.2f} ulp of the "
              f"term scale, rel L2 err {rel:.1e} (the A4 output against it: {rel4:.1e})", flush=True)
        # exact: sums exact in any order → every output element fixed by the formula
        We = synth_exact(W)
        he = make(m, We, 1)
        ge = torch.Generator(device="cuda").manual_seed(11)
        xe = (torch.randint(-4, 5, (64, H), device="cuda", generator=ge).float() * 0.5).to(torch.bfloat16)
        oe, ie, we = m.forward(he, sc, KA16, xe, shared)
        r, mg = ref_out_a16(We, xe, ie, we, shared)
        nbad = int((oe.float() != r).sum())
        ue = ulps(oe.float(), r, mg)
        ok = nbad == 0
        ok_all &= ok
        print(f"[a16] {'OK' if ok else 'FAIL'} exact M 64 (sums exact in any order): {oe.numel() - nbad}/{oe.numel()} "
              f"outputs bitwise the recipe's op (max {ue.max().item():.2f} ulp) · distinct {m.distinct(sc)}", flush=True)
        m.free(he)
        del We, he
        torch.cuda.empty_cache()
        # batch / forms
        bad = []
        for i in range(64):
            o1, i1, _ = m.forward(h4, sc, KA16, x64[i:i + 1].contiguous(), shared[i:i + 1].contiguous())
            if not (torch.equal(o1, o16[i:i + 1]) and torch.equal(i1, i16[i:i + 1])):
                bad.append(i)
        x200, s200 = x8[:200].contiguous(), sh8[:200].contiguous()
        o200, _, _ = m.forward(h4, sc, KA16, x200, s200)  # two passes (128 + 72)
        oa_, _, _ = m.forward(h4, sc, KA16, x200[:128].contiguous(), s200[:128].contiguous())
        ob_, _, _ = m.forward(h4, sc, KA16, x200[128:].contiguous(), s200[128:].contiguous())
        oc_, _, _ = m.forward(h4, sc, KA16, x200[:64].contiguous(), s200[:64].contiguous())
        pieces = torch.equal(o200, torch.cat([oa_, ob_])) and torch.equal(o200[:64], oc_)
        forms, scl = [], []
        was = m.patch_on("moe_route_first")
        for M_ in (1, 6, 12, 24, 64):
            xx, ss = x8[:M_].contiguous(), sh8[:M_].contiguous()
            m.set_patch("moe_route_first", False)
            f0, j0, _ = m.forward(h4, sc, KA16, xx, ss, True)
            m.set_patch("moe_route_first", True)
            f1, j1, _ = m.forward(h4, sc, KA16, xx, ss, True)
            if not (torch.equal(f0, f1) and torch.equal(j0, j1)):
                forms.append(M_)
            fx, _, _ = m.forward(hx, sc, KA16, xx, ss, True)
            if not torch.equal(fx, f1):
                scl.append(M_)
        m.set_patch("moe_route_first", was)
        ok = not bad and pieces and not forms and not scl
        ok_all &= ok
        print(f"[a16] {'OK' if ok else 'FAIL'} batch: M 64 == rows alone {64 - len(bad)}/64 · M 200 (two passes) == its "
              f"pieces {pieces} · routing + experts == whole launch at M 1, 6, 12, 24, 64 {not forms} · compressed == "
              f"expanded scales {not scl}" + (f" · differ: forms {forms} scales {scl}" if forms or scl else ""), flush=True)
        # ms: kDec A4 → kDecA16 (P2609 as served)
        for M_ in (1, 6, 12, 24):
            xx = x8[:M_].contiguous()
            t = {0: [], KA16: []}
            for _ in range(5):
                for kd in (0, KA16):
                    t[kd].append(m.time_ms(h4, sc, kd, xx, 9))
            m.forward(h4, sc, KA16, xx)
            nd = m.distinct(sc)
            a_, b_ = statistics.median(t[0]), statistics.median(t[KA16])
            fl, _ = floor_ms(M_, nd, m.bytes(h4)[0] / E)
            print(f"[a16] ms M {M_} ({nd} experts): A4 {a_:.4f} [{min(t[0]):.4f} … {max(t[0]):.4f}] → A16 {b_:.4f} "
                  f"[{min(t[KA16]):.4f} … {max(t[KA16]):.4f}] ms ({(b_ / a_ - 1) * 100:+.1f} %) · bytes floor {fl:.4f}",
                  flush=True)

    if any(p_ == "ms" or p_.startswith("ms:") for p_ in parts):  # one timed run: base (P2707, P1200, P2602 off, expanded scales) | the regime's runtime patches (prefill) | + P1200
        bc_, esc = m.bytes(h4)
        ebc = bc_ / E  # mean compressed expert bytes (pool included)
        pts = (("decode", 0, 1), ("mid", 0, 6), ("mid", 0, 24), ("mid", 0, 64), ("prefill", 1, 4096), ("prefill", 1, 8192))
        only = [int(v) for p_ in parts if p_.startswith("ms:") for v in p_[3:].split(",")]  # ms:1,8192 = those points
        for name, kind, M in pts:
            if only and M not in only:
                continue
            xx = x8[:M].contiguous()
            pn = [] if kind == 0 else ["moe_pf_t128", "moe_pf_router2"]
            nw = [] if kind == 0 else ["moe_pf_hg"]  # the newest patches (off in the first columns)
            res, plan = [], []
            cols = [("base", hx, False, 0)] + ([("+" + " +".join(pn), hx, True, 0)] if pn else [])
            cols += [("+ moe_scale4", h4, True, 0)]
            cols += [("+ " + nw_, h4, True, i + 1) for i, nw_ in enumerate(nw)]
            if "new" in parts:  # new: only the newest patch, off → on with everything else on (earlier columns: records)
                if not nw:
                    continue
                cols = [("all on − " + nw[-1], h4, True, len(nw) - 1), ("+ " + nw[-1], h4, True, len(nw))]
            for label, hh, on, k in cols:
                for p_ in pn:
                    m.set_patch(p_, on)
                for i, nw_ in enumerate(nw):
                    m.set_patch(nw_, i < k)
                m.forward(hh, sc, kind, xx)
                nd = m.distinct(sc)
                res.append((label, time_ms(m, hh, sc, kind, xx)))
                if kind == 0:
                    m.forward(hh, sc, kind, xx)
                    plan.append(m.phases(sc)[4])
            if nw and "new" not in parts:  # the down + combine stage alone (stage events), before → after the newest patch
                fl = torch.empty(32 << 20, device="cuda")
                dn = []
                for k in (len(nw) - 1, len(nw)):
                    for i, nw_ in enumerate(nw):
                        m.set_patch(nw_, i < k)
                    t = []
                    for i in range(6):
                        fl.sum()
                        r = m.pf_prof(h4, sc, xx)
                        if i:
                            t.append(r[2])
                    dn.append(sorted(t)[2])
                print(f"[ms] prefill M {M} down + combine stage: {dn[0]:.3f} → {dn[1]:.3f} ms (+ {nw[-1]})", flush=True)
            fx, ks = floor_ms(M, nd)
            fc, _ = floor_ms(M, nd, ebc)
            print(f"[ms] W4A4 {name} M {M} ({nd} experts): " + " · ".join(f"{l} {t:.3f}" for l, t in res) +
                  f" ms · floor {fx:.3f} expanded / {fc:.3f} compressed ({ks}) · ×{res[0][1] / fx:.2f} → "
                  f"×{res[-1][1] / fc:.2f}" + (" · plan ready " + " / ".join(f"{u:.1f}" for u in plan) + " µs"
                                               if plan else ""), flush=True)

    m.scratch_free(sc)
    if hx is not None:
        m.free(hx)
    m.free(h4)
    print(f"[moe] {'OK' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["ref", "batch", "chunk", "patch", "ms"]))
