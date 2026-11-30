#!/usr/bin/env python3
"""MoE family (engine/src/kernels/moe/) on synthetic NVFP4 experts in the checkpoint's layout (288 experts, this rank's
1024-row slices; e4m3 scales with zero / subnormal bytes mixed in; distinct gate / up / down globals, some experts
scaled so the SwiGLU clamp at 10 fires), per-expert input scales reduced as upstream (FlashInfer path: the max over
experts for gate/up and for down), random bf16 rows and router. Decoder format fmt_nvfp4_a4 (W4A4) unless noted.

  quant   the kernel's NVFP4 rows of x (kDec M 64 and kPrefill 4096) == upstream's ref_nvfp4_quant in torch, bitwise
          (codes by value, scale bytes)
  ref     M = 64 (kDec): router logits vs fp32 x·Wrᵀ; routing vs the official formula on the kernel's logits; out vs a
          torch emulation of the official op (quantized x / h, e2m1·e4m3 products in fp32, α = weight_scale_2 ·
          input_scale, bf16 g / u / h / y, FP32 router weights, bf16(routed + shared)) — in bf16 ulps of the term scale
  batch   kDec M = 64 == each row alone (M = 1), bitwise
  chunk   kPrefill M = 4096 == two calls of 2048 rows, bitwise; and its first 64 rows == the kDec call
  ms      decode M = 1, mid M = 64, prefill M = 4096 (median of 5 calls, L2 flushed) vs the floor:
          bytes = distinct experts × 7,077,888 + router 2,359,296 at 273 GB/s; FLOPs = 2·M·8·(2·1024·4096 + 4096·1024)
          at 90 TFLOPS (bf16 rate; the FP4 MMA is faster) + router; floor = max
  mtp     the MTP experts' format: W4A16 (fmt_nvfp4) vs W4A4 kDec ms at M = 1, 4
usage: python3 engine/tests/test_moe.py [quant ref batch chunk ms mtp]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

E, H, I, K = 288, 4096, 1024, 8
EXPERT_B, ROUTER_B = 7_077_888, 2_359_296
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False


def synth(seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"

    def codes(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev, generator=g)

    def scales(*shape):  # e4m3 bytes 0x30 … 0x48 (0.5 … 4.5), ~1 % zero / subnormal (0x00 … 0x07)
        s = torch.randint(0x30, 0x49, shape, dtype=torch.uint8, device=dev, generator=g)
        sub = torch.randint(0, 8, shape, dtype=torch.uint8, device=dev, generator=g)
        pick = torch.rand(shape, device=dev, generator=g) < 0.01
        return torch.where(pick, sub, s)

    W = dict(gate=codes(E, I, H // 2), up=codes(E, I, H // 2), down=codes(E, H, I // 2),
             gate_s=scales(E, I, H // 16), up_s=scales(E, I, H // 16), down_s=scales(E, H, I // 16))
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


def dq_rows(codes, sc):
    """kernel NVFP4 rows: codes [R, C/2] + scales [R, C/16] → e2m1 values [R, C] and fp32 scales [R, C/16]"""
    lut = FP4.to(codes.device)
    v = torch.stack([lut[(codes & 15).long()], lut[(codes >> 4).long()]], -1).reshape(codes.shape[0], -1)
    return v, sc.view(torch.float8_e4m3fn).float()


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
    gs1 = 1.0 / torch.tensor(W["a1"], dtype=torch.float32).item()
    a1 = torch.tensor(W["a1"], dtype=torch.float32)
    xq, xs = ref_quant(x.float(), gs1)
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


def floor_ms(M, nd):
    byt = nd * EXPERT_B + ROUTER_B
    fl = 2 * M * K * (2 * I * H + H * I) + 2 * M * E * H
    fb, ff = byt / 273e9 * 1e3, fl / 90e12 * 1e3
    return max(fb, ff), "bytes" if fb >= ff else "FLOPs"


def main(parts):
    m = ext.load("moe", ["src/kernels/moe/moe.cu"], log="/tmp/moe-build.log")
    print("[moe] built", flush=True)
    W = synth()
    h4 = make(m, W, 1)
    sc = m.scratch(4096)
    torch.cuda.synchronize()
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(4096, H, device="cuda", generator=g).to(torch.bfloat16)
    x64 = x[:64].contiguous()
    shared = (torch.randn(64, H, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    gs1 = 1.0 / torch.tensor(W["a1"], dtype=torch.float32).item()
    ok_all = True
    out64, ids64, w64 = m.forward(h4, sc, 0, x64, shared)
    lg64 = m.logits(sc, 64).clone()
    nd64 = m.distinct(sc)
    xq64, xs64 = [t.clone() for t in m.last_xq(sc, 64)]

    if "quant" in parts:
        rq, rs = ref_quant(x64, gs1)
        kv, _ = dq_rows(xq64, xs64)
        ok1 = torch.equal(kv, rq) and torch.equal(xs64, rs)
        m.forward(h4, sc, 1, x)
        pq, ps = m.last_xq(sc, 4096)
        rq2, rs2 = ref_quant(x, gs1)
        pv, _ = dq_rows(pq, ps)
        ok2 = torch.equal(pv, rq2) and torch.equal(ps, rs2)
        ok = ok1 and ok2
        ok_all &= ok
        print(f"[quant] {'OK' if ok else 'FAIL'} x → NVFP4 vs upstream ref_nvfp4_quant: kDec 64 rows {ok1} "
              f"({int((kv != rq).sum())} codes, {int((xs64 != rs).sum())} scales differ) · kPrefill 4096 rows {ok2} "
              f"({int((pv != rq2).sum())}, {int((ps != rs2).sum())})")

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

    if "ms" in parts:
        for name, kind, M in (("decode", 0, 1), ("mid", 0, 64), ("prefill", 1, 4096)):
            xx = x[:M].contiguous()
            m.forward(h4, sc, kind, xx)
            nd = m.distinct(sc)
            t = time_ms(m, h4, sc, kind, xx)
            if kind == 0:
                m.forward(h4, sc, kind, xx)
                ph = m.phases(sc)
                print(f"[ms] {name} M {M} phases (µs from the first warp): logits {ph[0]:.1f} · top-k {ph[1]:.1f} · "
                      f"plan {ph[2]:.1f} · gate/up done {ph[3]:.1f} · end {ph[4]:.1f}")
            else:
                torch.empty(32 << 20, device="cuda").sum()
                pp = m.pf_prof(h4, sc, xx)
                print(f"[ms] {name} M {M} stages: routing + x quant {pp[0]:.3f} (router GEMM {pp[3]:.3f}) · gate/up "
                      f"{pp[1]:.3f} · down + chain combine {pp[2]:.3f} ms")
            fl, kind_s = floor_ms(M, nd)
            print(f"[ms] W4A4 {name} M {M}: {t:.3f} ms · floor {fl:.3f} ms ({kind_s}, {nd} distinct experts) · "
                  f"×{t / fl:.2f}", flush=True)

    if "mtp" in parts:
        h16 = make(m, W, 0)
        res = []
        for M in (1, 4):
            xx = x[:M].contiguous()
            t16, t4 = time_ms(m, h16, sc, 0, xx), time_ms(m, h4, sc, 0, xx)
            res.append((M, t16, t4))
        print("[mtp] kDec ms W4A16 vs W4A4: " + " · ".join(f"M {M}: {a:.3f} vs {b:.3f}" for M, a, b in res) +
              f" → {'W4A4' if sum(b for _, _, b in res) < sum(a for _, a, _ in res) else 'W4A16'} faster")
        m.free(h16)
    m.scratch_free(sc)
    m.free(h4)
    print(f"[moe] {'OK' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["quant", "ref", "batch", "chunk", "ms", "mtp"]))
