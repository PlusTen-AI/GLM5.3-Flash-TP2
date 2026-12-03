#!/usr/bin/env python3
"""test_vision.py — the vision tower (engine/src/model/vision.{h,cc}, kernels/vision: vision.cu and the common vit.cu)
on rank 0's weights, one GPU.

  python3 engine/tests/test_vision.py build   compile the binding only
  python3 engine/tests/test_vision.py check   one run of what decides:
      inputs   one 1024×1024 image (glm53f_vision_ref.synthetic) and one short video (4 frames 196×140 → 2 temporal
               groups), preprocessed by server/media.py, encoded by the engine in one call
      tower    the reference (tools/ref/glm53f_vision_ref.py Tower.forward) vs upstream's module code on the image;
               engine vs the reference stage by stage, set against the reference's own floor (fp32 vs fp64 sums)
      ms       the image's encode (5 back-to-back, events) vs its FLOP floor (bf16 90 / fp8 180 TFLOPS, tools/floor.py)
  G53_TREE=vision tools/tp2.sh vhook python3 engine/tests/test_vision.py hook   (TP2; tp2.sh appends --rank / --head-ip)
      the engine's hook (model.h set_input_embeds): a chat request with one image through server/chat.py + media.py
      (render, fetch a data URL, preprocess, expand) and media.feed into one prompt step — the image rows' input
      embeddings after the all-reduce (tap "embed") == the tower's output, bitwise; then greedy tokens to read
The tensor table: <work>/dev/vision/table.tsv (written by tools/tensor_table.py if missing).
"""
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
sys.path.insert(0, os.path.join(ROOT, "server"))
MODEL = os.environ.get("G53_MODEL", "/models/GLM-5.3-Flash-FP4-Local")
WD = "/work/dev/vision" if os.path.isdir("/work/dev/vision") else "/tmp"
TABLE = os.environ.get("G53_TABLE", f"{WD}/table.tsv")
if os.path.isdir(f"{WD}/upstream"):  # upstream vLLM's multimodal.py copied beside the run (ref/ is not synced)
    os.environ.setdefault("G53_UPSTREAM", f"{WD}/upstream")
SRC = ["src/model/vision.cc", "src/kernels/vision/vision.cu", "src/kernels/vision/vit.cu", "src/kernels/gemm/gemm.cu",
       "src/core/weights.cc", "src/model/patches.cc"]
BF = torch.bfloat16


def mod():
    log = f"{WD}/vision-build.log"
    try:
        return ext.load("vision_test", SRC, log=log)
    except Exception as x:  # noqa: BLE001
        print(f"[vision] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
        sys.exit(1)


def table():
    if not os.path.exists(TABLE):
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/tensor_table.py"), MODEL, TABLE], check=True,
                       stdout=subprocess.DEVNULL)
    return TABLE


def floor_ms(grids):
    """FLOP floor of one encode: GEMMs at bf16 90 / MXFP8 180 TFLOPS, attention at 90."""
    P = sum(t * h * w for t, h, w in grids)
    att = sum(t * (h * w) ** 2 for t, h, w in grids) * 4 * 1024
    bf = 2 * P * 1216 * 1024 + 24 * (2 * P * 1024 * (8192 + 4096) + att) + \
        2 * (P // 4) * 4096 * (4096 + 4096 + 20480 + 10240)
    fp8 = 24 * 2 * P * 1024 * (3072 + 1024)
    return (bf / 90e12 + fp8 / 180e12) * 1e3


def check():
    import numpy as np
    import glm53f_vision_ref as R
    import media
    m = mod()
    gib = m.init(MODEL, table(), 32768, 8192, 8192)
    print(f"[vision] tower on GPU · {gib:.2f} GiB (weights + workspaces)")
    M = media.Media(MODEL)
    img, gi = media.preprocess_frames([R.synthetic(1024, 1024)], False)
    vid, gv = media.preprocess_frames([R.synthetic(196, 140, seed=s) for s in range(4)], True)
    print(f"[vision] image grid {gi} ({img.shape[0]} patches) · video grid {gv} ({vid.shape[0]} patches)")
    nt = torch.from_numpy(M.norm_table())
    ch = torch.arange(3).repeat_interleave(392).unsqueeze(0)
    tw = R.Tower(MODEL)
    # the engine: image + video in one encode (two sequences + a 2-group clip in one call)
    e = m.encode(torch.from_numpy(np.concatenate([img, vid])), [list(gi), list(gv)], True)
    taps = dict(m.taps())
    ok, r0 = True, 0
    for name, p, g in (("image", img, gi), ("video", vid, gv)):
        P = p.shape[0]
        pix = nt[ch, torch.from_numpy(p).long()].to(BF).cuda()
        T = {}
        with torch.no_grad():
            r32 = tw.forward(pix, [g], taps=T)
            r64 = tw.forward(pix, [g], mm=torch.float64)
            if name == "image":  # the reference vs upstream's own module code (stub vllm), one image
                u = R.compare(r32, R.upstream(tw, pix, [g]))
                print(f"[vision] image: reference vs upstream module    max {u[0]:.3e} · mean {u[1]:.3e} · "
                      f"min row cos {u[2]:.6f}")
        fl = R.compare(r32, r64)
        print(f"[vision] {name}: reference floor (fp32 vs fp64)  max {fl[0]:.3e} · mean {fl[1]:.3e} · "
              f"min row cos {fl[2]:.6f}")
        for k, rows in (("embed", P), ("block0", P), ("block23", P), ("post", P), ("merge_in", P // 4)):
            o = r0 if rows == P else r0 // 4
            c = R.compare(taps[k][o:o + rows], T[k])
            print(f"[vision] {name}: {k:8s} engine vs reference  max {c[0]:.3e} · mean {c[1]:.3e} · "
                  f"min row cos {c[2]:.6f}")
        c = R.compare(e[r0 // 4:(r0 + P) // 4], r32)
        # the tower amplifies rounding noise (24 blocks, W8A8 attention inputs): the reference's own fp32-vs-fp64
        # difference is the yardstick — the engine within 3× of it (mean error, and 1 − the worst row's cosine)
        good = c[1] <= max(3 * fl[1], 1e-3) and 1 - c[2] <= max(3 * (1 - fl[2]), 1e-4)
        print(f"[vision] {name}: out      engine vs reference  max {c[0]:.3e} · mean {c[1]:.3e} · "
              f"min row cos {c[2]:.6f} → {'within 3× the floor' if good else 'OUTSIDE 3× the floor'}")
        ok &= good
        r0 += P
    ms = m.time_encode(torch.from_numpy(img), [list(gi)], 5)
    fm = floor_ms([gi])
    print(f"[vision] ms: image {gi} encode {ms:.2f} ms · floor {fm:.2f} ms ({ms / fm:.2f}×)")
    m.close()
    print(f"[vision] {'PASS' if ok else 'FAIL'}")
    return ok


def hook():
    """TP2: one prompt step with an image's rows given (module doc)."""
    import argparse
    import base64
    import io
    from PIL import Image, ImageDraw, ImageFont
    import chat as C
    import media
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--head-ip", required=True)
    ap.add_argument("--port", type=int, default=29611)
    ap.add_argument("--tokens", type=int, default=40)
    a = ap.parse_args()
    R0 = a.rank == 0
    say = print if R0 else (lambda *x, **k: None)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    im = Image.new("RGB", (448, 224), "white")
    dr = ImageDraw.Draw(im)
    dr.ellipse((300, 40, 420, 160), fill=(220, 30, 30))
    dr.text((20, 70), "GLM 42", fill="black", font=ImageFont.load_default(size=64))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    ch = C.Chat(MODEL)
    msgs = C.normalize_messages([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What is written in the image, and what shape is next to it? Answer in one sentence."}]}])
    rd = ch.render(msgs, thinking=False)
    P = ch.encode_chat(rd)
    sp = P.media.spans
    say(f"[vision] prompt {len(P)} rows · image {P.media.items[0].grid} → {sp[0].n} rows at {sp[0].row}")
    E = ext.load("engine", ext.engine_sources(), log=f"{WD}/engine-build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    import iface
    E.init(iface.cfg(MODEL, table(), a.rank, 2, a.head_ip, a.port, 1, 4096, 4096, 64))
    E.vision_init()

    class Peer:  # rank 1 holds no tower: the same given rows, zeros in its partial
        def vision_encode(self, *x):
            pass

        def vision_stage(self, *x):
            pass

        def set_input_embeds(self, rows):
            E.set_input_embeds(rows)
    E.set_taps(True)
    media.feed(E if R0 else Peer(), P.media, 0, len(P))
    lg = E.step(iface.LAST, list(P), list(range(len(P))), [0], [0, len(P)], False, [])
    ok = True
    if R0:
        emb = E.taps()["embed"]
        n, r0 = sp[0].n, sp[0].row
        got, want = emb[r0:r0 + n], E.vision_rows(True, n)
        ok = torch.equal(got.view(torch.int16), want.view(torch.int16))
        other = torch.equal(emb[r0 - 1].view(torch.int16), want[0].view(torch.int16))
        say(f"[vision] image rows' input embeddings == the tower's output: {'bitwise' if ok else 'DIFFER'} "
            f"(max |Δ| {(got.float() - want.float()).abs().max().item():.3e}; the row before is the token's: "
            f"{'no — WRONG' if other else 'yes'})")
    E.set_taps(False)
    out, pos = [], len(P)
    t = int(lg[0].argmax())
    for _ in range(a.tokens):
        out.append(t)
        if t in ch.eos:
            break
        lg = E.step(iface.DECODE, [t], [pos], [0], [0, 1], False, [])
        t, pos = int(lg[0].argmax()), pos + 1
    say(f"[vision] greedy: {ch.decode(out)!r}")
    E.close()
    say(f"[vision] hook {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if what == "hook":
        sys.exit(0 if hook() else 1)
    if what == "build":
        mod()
        print("[vision] built")
    else:
        sys.exit(0 if check() else 1)
