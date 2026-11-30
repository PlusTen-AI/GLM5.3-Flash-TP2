#!/usr/bin/env python3
"""MoE family (engine/src/kernels/moe/) on synthetic NVFP4 experts in the checkpoint's layout (288 experts, this rank's
1024-row slices; e4m3 scales with zero / subnormal bytes mixed in; distinct gate / up / down globals, some experts
scaled so the SwiGLU clamp at 10 fires), random bf16 rows and router.

  ref     M = 64 (kDec): router logits vs fp32 x·Wrᵀ; routing vs the official formula on the kernel's logits
          (vLLM topk_sigmoid); out vs the official op in torch (exact dequant, fp32 matmul, the b12x rounding points,
          FP32 router weights, bf16(routed + shared)) — in bf16 ulps.
  batch   M = 64 kDec rows == each row alone (M = 1), bitwise.
  chunk   kPrefill M = 4096 == two calls of 2048 rows, bitwise; and its first 64 rows == the kDec call above.
  ms      decode M = 1, mid M = 64, prefill M = 4096 (median of 5 calls, L2 flushed) vs the floor:
          bytes = distinct experts × 7,077,888 + router 2,359,296 at 273 GB/s; FLOPs = 2·M·8·(2·1024·4096 + 4096·1024)
          (+ router) at 90 TFLOPS; floor = max.
          (forward allocates its outputs — the caching allocator, no cudaMalloc in the timed span)
usage: python3 engine/tests/test_moe.py [ref batch chunk ms]"""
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
    return W


def deq(codes, sc, gl):
    """[R, C/2] u8 codes + [R, C/16] e4m3 → fp32 [R, C] = e2m1 · s (exact), times the fp32 global gl"""
    lut = FP4.to(codes.device)
    v = torch.stack([lut[(codes & 15).long()], lut[(codes >> 4).long()]], -1).reshape(codes.shape[0], -1)
    s = sc.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    return v * s * gl


def bf(t):
    return t.to(torch.bfloat16).float()


def ref_route(logits, bias):
    """vLLM topk_sigmoid on fp32 logits: slots = argmax rounds of s + bias (ties → lower id), w = s · (2.5 / Σ s)"""
    s = torch.sigmoid(logits)
    c = s + bias
    ids = torch.sort(c, dim=1, descending=True, stable=True).indices[:, :K]
    sv = torch.gather(s, 1, ids)
    tot = torch.zeros(sv.shape[0], device=sv.device)
    for k in range(K):
        tot = tot + sv[:, k]
    w = sv * (2.5 / torch.where(tot > 0, tot, torch.ones_like(tot)))[:, None]
    return ids.int(), w, c


def ref_out(W, x, ids, w, shared):
    """official op with the kernel's routing: g, u = bf16(x·W·g); h = bf16(silu(min(g,10))·clamp(u,±10)) (fp32 silu);
    y = bf16(h·Wdᵀ·gd); routed = bf16(Σ_k w_k y_k) fp32 slot order; out = bf16(routed + shared)"""
    M = x.shape[0]
    xf = x.float()
    y = torch.zeros(M, K, H, device=x.device)
    gl = W["glob"]
    for e in torch.unique(ids).tolist():
        rr, kk = (ids == e).nonzero(as_tuple=True)
        wg = deq(W["gate"][e], W["gate_s"][e], float(gl[e, 0]))
        wu = deq(W["up"][e], W["up_s"][e], float(gl[e, 1]))
        wd = deq(W["down"][e], W["down_s"][e], float(gl[e, 2]))
        xe = xf[rr]
        g = bf(xe @ wg.T)
        u = bf(xe @ wu.T)
        g = torch.clamp(g, max=10.0)
        u = torch.clamp(u, -10.0, 10.0)
        h = bf(g / (1 + torch.exp(-g)) * u)
        y[rr, kk] = bf(h @ wd.T)
    acc = torch.zeros(M, H, device=x.device)
    mag = torch.zeros(M, H, device=x.device)
    for k in range(K):
        acc = acc + w[:, k:k + 1] * y[:, k]
        mag = mag + (w[:, k:k + 1] * y[:, k]).abs()
    routed = bf(acc)
    if shared is not None:
        return bf(routed + shared.float()), mag + shared.float().abs()
    return routed, mag


def ulps(a, b, mag):
    """|a − b| in bf16 ulps of the element's term scale mag = Σ_k |w_k y_k| (+ |shared|): one ulp there is what a
    single bf16 flip of an intermediate moves the sum by (cancellation makes ulps of the result itself meaningless)"""
    m = mag.clamp_min(2.0 ** -120)
    ulp = torch.exp2(torch.floor(torch.log2(m)) - 7)
    return (a - b).abs() / ulp


def time_ms(m, h, sc, kind, x, iters=5):
    """median ms of single calls (events), a 128 MB read between calls (L2 holds clean lines, nothing of the call)"""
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


def b2b_ms(m, h, sc, kind, x, n=20):
    """ms a call of n calls queued back to back (launch latency overlapped, as inside a step)"""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    m.forward(h, sc, kind, x)
    a.record()
    for _ in range(n):
        m.forward(h, sc, kind, x)
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / n


def main(parts):
    m = ext.load("moe", ["src/kernels/moe/moe.cu"], log="/tmp/moe-build.log")
    print("[moe] built", flush=True)
    W = synth()
    h = m.alloc()
    m.pack(h, W["gate"], W["gate_s"], W["up"], W["up_s"], W["down"], W["down_s"], W["glob"], W["router"], W["bias"])
    sc = m.scratch(4096)
    torch.cuda.synchronize()
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(4096, H, device="cuda", generator=g).to(torch.bfloat16)
    x64 = x[:64].contiguous()
    shared = (torch.randn(64, H, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    res = {}
    ok_all = True

    if "ref" in parts or "batch" in parts or "chunk" in parts:
        out64, ids64, w64 = m.forward(h, sc, 0, x64, shared)
        lg64 = m.logits(sc, 64).clone()
        nd64 = m.distinct(sc)
        res["dec64"] = (out64, ids64, w64)

    if "ref" in parts:
        lref = x64.float() @ W["router"].float().T
        lerr = ((lg64 - lref).abs().max() / lref.abs().max()).item()
        rid, rw, c = ref_route(lg64, W["bias"])
        same_ids = (rid == ids64).all(1)
        # a row whose 8th / 9th choices are within fp32 noise may legitimately differ (sigmoid: torch vs __expf)
        cs = torch.sort(c, 1, descending=True).values
        tie = (cs[:, K - 1] - cs[:, K]).abs() < 1e-6
        idsok = bool((same_ids | tie).all())
        werr = ((w64 - rw).abs().max()).item() if same_ids.any() else 0.0
        o, mag = ref_out(W, x64, ids64, w64, shared)
        u = ulps(out64.float(), o, mag)
        q999 = torch.quantile(u.flatten(), 0.999).item()
        exact = (u == 0).float().mean().item()
        ok = lerr < 1e-5 and idsok and werr < 1e-5 and q999 <= 1.0 and u.max().item() <= 2
        ok_all &= ok
        print(f"[ref] {'OK' if ok else 'FAIL'} M 64: logits rel err {lerr:.1e} · ids {int(same_ids.sum())}/64 rows "
              f"same ({int(tie.sum())} near ties) · w max err {werr:.1e} · out vs official op: {100 * exact:.2f} % "
              f"bit-equal, 99.9 % within {q999:.2f} ulp, max {u.max().item():.2f} ulp of the term scale · "
              f"distinct experts {nd64}")

    if "batch" in parts:
        out64 = res["dec64"][0]
        bad = 0
        for i in range(64):
            o1, i1, _ = m.forward(h, sc, 0, x64[i:i + 1].contiguous(), shared[i:i + 1].contiguous())
            bad += int(not torch.equal(o1, out64[i:i + 1]) or not torch.equal(i1, res["dec64"][1][i:i + 1]))
        ok = bad == 0
        ok_all &= ok
        print(f"[batch] {'OK' if ok else 'FAIL'} kDec M 64 == rows alone: {64 - bad}/64 rows bitwise")

    if "chunk" in parts:
        oa, ia, _ = m.forward(h, sc, 1, x)
        ob1, _, _ = m.forward(h, sc, 1, x[:2048].contiguous())
        ob2, _, _ = m.forward(h, sc, 1, x[2048:].contiguous())
        ok1 = torch.equal(oa, torch.cat([ob1, ob2]))
        # kPrefill rows == kDec rows (same chains): the M 64 call without the shared join
        od, idd, _ = m.forward(h, sc, 0, x64)
        ok2 = torch.equal(oa[:64], od) and torch.equal(ia[:64], idd)
        ok = ok1 and ok2
        ok_all &= ok
        print(f"[chunk] {'OK' if ok else 'FAIL'} kPrefill 4096 == 2048 + 2048: {ok1} · kPrefill rows 0…63 == kDec: {ok2}")

    if "ms" in parts:
        rows = []
        for name, kind, M in (("decode", 0, 1), ("mid", 0, 64), ("prefill", 1, 4096)):
            xx = x[:M].contiguous()
            m.forward(h, sc, kind, xx)
            nd = m.distinct(sc)
            t = time_ms(m, h, sc, kind, xx)
            if kind == 0:
                m.forward(h, sc, kind, xx)
                ph = m.phases(sc)
                print(f"[ms] {name} M {M} phases (µs from the first warp, one call): logits {ph[0]:.1f} · top-k "
                      f"{ph[1]:.1f} · plan {ph[2]:.1f} · gate/up done {ph[3]:.1f} · end {ph[4]:.1f}; "
                      f"back-to-back calls {b2b_ms(m, h, sc, kind, xx):.3f} ms a call")
            if kind == 1:
                torch.empty(32 << 20, device="cuda").sum()
                pp = m.pf_prof(h, sc, xx)
                print(f"[ms] {name} M {M} stages (one call): routing {pp[0]:.3f} (router GEMM {pp[3]:.3f}) · gate/up "
                      f"{pp[1]:.3f} · down + combine {pp[2]:.3f} ms")
            byt = nd * EXPERT_B + ROUTER_B
            fl = 2 * M * K * (2 * I * H + H * I) + 2 * M * E * H
            fb, ff = byt / 273e9 * 1e3, fl / 90e12 * 1e3
            fl_ms = max(fb, ff)
            rows.append((name, M, nd, t, fl_ms, "bytes" if fb >= ff else "FLOPs"))
            print(f"[ms] {name} M {M}: {t:.3f} ms · floor {fl_ms:.3f} ms ({'bytes' if fb >= ff else 'FLOPs'}, "
                  f"{nd} distinct experts) · ×{t / fl_ms:.2f}", flush=True)
    m.scratch_free(sc)
    m.free(h)
    print(f"[moe] {'OK' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["ref", "batch", "chunk", "ms"]))
