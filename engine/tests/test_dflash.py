"""test_dflash.py — the DFlash2 drafter (engine/src/model/dflash.h; incoai/GLM-5.3-Flash-DFlash2 @6cc6c481), TP2 only:
  G53_TREE=<t> G53_GPU_LOCK=1 tools/tp2.sh dflash python3 engine/tests/test_dflash.py check|speed
(tools/tp2.sh appends --rank / --head-ip).
  check  one thinking + code prompt (the checkpoint's chat template) prefilled with taps: the target's aux rows == the
         mean of the mHC streams entering layers 6 15 25 34 43; the first block (greedy, the target's MXFP8 head) vs a
         torch reference of upstream vLLM @1b9e16f's forward on the same aux rows (rank 0: qwen3_dflash.py context K/V +
         layers, qwen3_dflash2.py convs + selector, dflash/speculator.py fill-in layout; o / down as TP2 partials):
         final hidden rows, top-16 candidates and logits, selector scores, greedy walk; then greedy rounds with DFlash2
         drafting == plain decoding of the same prompt (48 tokens)
  speed  one engine with the drafters the variants name (G53_PATCHES=+dflash_w4 adds the NVFP4 variant): per variant
         and c = 1 / 4 the same prompt, serving sampling (generation_config: T 1.0, top_p 0.95), rounds until ~3K
         tokens: round wall ms, tokens a round a sequence, tok/s, acceptance a_i = P(≥ i drafts accepted) and accepted
         drafts a round, verify / draft ms (core/spec events), drafts verified a round. Variants name=kind:N[:w4][:a]
         (a: P684 spec_adapt — the MTP's drafts a round by its stopping rule, at most N, in single-sequence rounds;
         2 a sequence at c 4). With an :a variant, first P684's exactness: greedy rounds with the rule's pieces ==
         plain decoding; T 1.0 with every threshold 0 (the base's lengths through P684's pieces, c 4 too) == the base
         bitwise (c 1 and c 4); T 1.0 with the rule: the tokens == the base's (2 drafts) through every round before
         the first round of another length; after the variants, its c 4 tokens == mtp:2's (rounds of ≥ 2 sequences and
         first drafts: the base's 2)
  gdr    the drafter chooser at every temperature and round size (patches 3309 pick_every, 3310 pick_shared), one
         engine as the server makes it (8 slots, the MTP + DFlash2): parts (--parts)
           bits  4 sequences in shared rounds (two greedy, two sampled; slots 0 / 2 on DFlash2, 1 / 3 the chooser's):
                 the greedy ones == plain decoding; then each slot alone replaying its trace (the same drafters and
                 counts a round): every token and the traces identical — batched DFlash2 == alone, mixed rounds ==
                 each alone (sampled tokens too: the same draws need the same drafts, q rows and verify logits)
           b1s   one sampled sequence (served sampling, ~7K-token context + the bench's coding / prose task): arms the
                 MTP / DFlash2 / the base chooser (P3302: greedy replies only) / P3309 — the round's split, rows, tokens, rounds by
                 drafter, probes
           b1g   the same at temperature 0 on the lane's short code / prose prompts (effort low), tokens across arms
           b4    4 sequences: the lane's code at T 0, the bench's coding and prose sampled — base (3309 / 3310 off)
                 vs new (on)
         (--doc: the context text; --ntok: tokens a reply per part)
Rank 0 prints."""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402
import iface  # noqa: E402  (server/, on the path through ext)

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("check", "speed", "gdr"))
ap.add_argument("--doc", default="", help="gdr: a text file whose start is the bench-like prompts' context")
ap.add_argument("--parts", default="bits,b1s,b1g,b4", help="gdr: the parts to run")
ap.add_argument("--ntok", default="256,768,512,320,512", help="gdr: tokens a reply — bits, b1s, b1g, b4 lane, b4 lite")
ap.add_argument("--b4arms", default="base,new", help="gdr: the b4 part's arms (base: P3309 / P3310 off, new: on)")
ap.add_argument("--b1arms", default="mtp,dflash,base,new", help="gdr: the b1s / b1g parts' arms")
ap.add_argument("--model", default="/models/GLM-5.3-Flash-FP4-Local")
ap.add_argument("--draft", default="/models/GLM-5.3-Flash-DFlash2")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--tokens", type=int, default=3072, help="speed: tokens a case (c = 4: a quarter a stream)")
ap.add_argument("--variants", default="mtp2=mtp:2;dfl7=dflash:7;dfl3=dflash:3;dfl7w4=dflash:7:w4")
ap.add_argument("--temp", type=float, default=-1.0, help="speed: temperature (default: generation_config's)")
ap.add_argument("--mtp-nd", type=int, default=0, help="speed: the MTP's drafts at init (0: the variants' most)")
a = ap.parse_args()
R0 = a.rank == 0
EOS = (154820, 154827, 154829)
PROMPT = (  # the server's acceptance run (2026-11-30)
    "Write a complete, single-file Python 3.11 implementation of a small in-memory SQL engine. Requirements:\n"
    "1. A tokenizer for SELECT statements (identifiers, quoted strings, integers, floats, operators = != < <= > >=, "
    "commas, parentheses, keywords SELECT FROM WHERE AND OR NOT ORDER BY ASC DESC LIMIT, and COUNT/SUM/AVG/MIN/MAX).\n"
    "2. A recursive-descent parser producing a typed AST (dataclasses) with correct AND/OR/NOT precedence and "
    "parentheses.\n"
    "3. An executor over tables given as lists of dicts: projection, WHERE filtering, GROUP BY with the aggregates, "
    "ORDER BY on several keys, LIMIT.\n"
    "4. Helpful error messages with the column position for syntax errors.\n"
    "5. A unittest test suite with at least 15 tests covering each feature and the error cases.\n"
    "Use type hints and docstrings. Output the whole file in one code block, then a short explanation.")


def say(*x):
    if R0:
        print(*x, flush=True)


def prompt_ids(times=1):
    import jinja2
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    tmpl = env.from_string(open(os.path.join(a.model, "chat_template.jinja"), encoding="utf-8").read())
    text = tmpl.render(messages=[{"role": "user", "content": "\n\n".join([PROMPT] * times)}], add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False).ids


def engine(slots, ctx, nd, drafter, lr=64):
    E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    E.init(iface.cfg(a.model, a.table, a.rank, 2, a.head_ip, a.port, slots, ctx, 4096, lr, True,
                     {"kind": drafter, "n": nd}, "", {"draft_dir": a.draft}))
    return E


def prefill(E, slot, ids):
    E.reset(slot)
    return E.step(iface.LAST, ids, list(range(len(ids))), [slot], [0, len(ids)], False, [])


# ---- the torch reference (upstream vLLM @1b9e16f DFlash2 forward, bf16 operands as there) --------------------------
B16 = torch.bfloat16


def rms(x, w, eps=1e-5):  # vLLM RMSNorm: fp32 stats, x·rsqrt → bf16, × weight (bf16)
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(B16)
    return (y.float() * w.float()).to(B16)


def lin(x, w):  # F.linear bf16 (fp32 accumulate, one rounding)
    return torch.matmul(x.float(), w.float().t()).to(B16)


def lin_tp2(x, w):  # RowParallelLinear at TP2: two input halves, each rounded, summed (bf16 all-reduce)
    h = x.shape[-1] // 2
    p0 = torch.matmul(x[..., :h].float(), w[:, :h].float().t()).to(B16)
    p1 = torch.matmul(x[..., h:].float(), w[:, h:].float().t()).to(B16)
    return (p0.float() + p1.float()).to(B16)


def rope(x, pos, inv):  # neox, cos / sin cache in bf16 (vLLM RotaryEmbedding cache .to(dtype)); fp32 math, one rounding
    f = pos.float()[:, None] * inv[None, :]
    c, s = f.cos().to(B16).float(), f.sin().to(B16).float()
    c, s = c[:, None, :], s[:, None, :]
    x1, x2 = x[..., :64].float(), x[..., 64:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(B16)


def conv(x, coef, side, base, R):  # _dflash2_grouped_conv_kernel (fp32, taps 2), rows in blocks of R
    M = x.shape[0]
    d = coef.view(M, 2, 2, 256)[:, side].float()  # [M][tap][group]
    b = base.view(2, 2, 4096)[side].float()       # [tap][4096]
    c0 = b[0][None, :] + d[:, 0].repeat_interleave(16, -1)
    c1 = b[1][None, :] + d[:, 1].repeat_interleave(16, -1)
    xf = x.float()
    prev = torch.zeros_like(xf)
    prev[1:] = xf[:-1]
    first = (torch.arange(M, device=x.device) % R == 0)[:, None]
    prev = torch.where(first, torch.zeros_like(prev), prev)
    return (c0 * xf + c1 * prev).to(B16)


def reference(W, head, emb_rows, aux, ctx_pos, q_last, q_pos, N, rank_heads=False):
    """aux [n][20480] bf16 of positions ctx_pos; the block [q_last, mask × N] at q_pos …; → out [N+1][4096], logits of
    rows 1 … N [N][V] fp32 (the bf16-exact MXFP8 head), hp [N][256]"""
    dev = aux.device
    R = N + 1
    inv = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32, device=dev) / 128))
    c = lin(aux, W["fc.weight"])
    cn = rms(c, W["hidden_norm.weight"])
    cpos = torch.tensor(ctx_pos, device=dev)
    bpos = torch.arange(q_pos, q_pos + R, device=dev)
    h = emb_rows  # [R][4096] (embed of [q_last, mask × N])
    res = None
    for l in range(5):
        p = f"layers.{l}."
        g = lambda n: W[p + n]  # noqa: E731
        # context K / V (qwen3_dflash.py precompute_and_store_context_kv)
        kc = lin(cn, g("self_attn.k_proj.weight")).view(-1, 8, 128)
        vc = lin(cn, g("self_attn.v_proj.weight")).view(-1, 8, 128)
        kc = rope(rms(kc, g("self_attn.k_norm.weight")), cpos, inv)
        # the layer (DFlash2Qwen3DecoderLayer.forward)
        if res is None:
            res = h
            x = rms(h, g("input_layernorm.weight"))
        else:
            res = (h.float() + res.float()).to(B16)
            x = rms(res, g("input_layernorm.weight"))
        cf = lin(x, g("attention_conv.kernel_projection.weight"))
        xc = conv(x, cf, 0, g("attention_conv.base_kernel"), R)
        q = rope(rms(lin(xc, g("self_attn.q_proj.weight")).view(R, 32, 128), g("self_attn.q_norm.weight")), bpos, inv)
        kb = rope(rms(lin(xc, g("self_attn.k_proj.weight")).view(R, 8, 128), g("self_attn.k_norm.weight")), bpos, inv)
        vb = lin(xc, g("self_attn.v_proj.weight")).view(R, 8, 128)
        K = torch.cat([kc, kb]).float()          # [n + R][8][128]
        V = torch.cat([vc, vb]).float()
        kpos = torch.cat([cpos, bpos])
        qf = q.float().view(R, 8, 4, 128)        # GQA: q head 4g + i → kv head g
        s = torch.einsum("rgih,kgh->rgik", qf, K) * (128 ** -0.5)
        ok = (kpos[None, :] >= bpos[:, None] - 2047) & (kpos[None, :] <= bpos[:, None] + 2047)  # non-causal window
        s = s.masked_fill(~ok[:, None, None, :], float("-inf"))
        o = torch.einsum("rgik,kgh->rgih", torch.softmax(s, -1), V).reshape(R, 4096).to(B16)
        a_ = lin_tp2(o, g("self_attn.o_proj.weight"))
        h = conv(a_, cf, 1, g("attention_conv.base_kernel"), R)
        res = (h.float() + res.float()).to(B16)
        x = rms(res, g("post_attention_layernorm.weight"))
        cf = lin(x, g("mlp_conv.kernel_projection.weight"))
        xc = conv(x, cf, 0, g("mlp_conv.base_kernel"), R)
        gt, up = lin(xc, g("mlp.gate_proj.weight")), lin(xc, g("mlp.up_proj.weight"))
        act = (torch.nn.functional.silu(gt.float()).to(B16).float() * up.float()).to(B16)
        m = lin_tp2(act, g("mlp.down_proj.weight"))
        h = conv(m, cf, 1, g("mlp_conv.base_kernel"), R)
    out = rms((h.float() + res.float()).to(B16), W["norm.weight"])
    logits = torch.cat([torch.matmul(out[1:].float(), head[i:i + 16384].float().t())
                        for i in range(0, head.shape[0], 16384)], -1)
    hp = lin(out[1:], W["candidate_selector.hidden_projection.weight"])
    return out, logits, hp


def edges_ref(W, ids, unary, hp, anchor):  # _score_edges_kernel: bf16(pred·hp) · succ, fp32, + unary
    pred, succ = W["candidate_selector.predecessor_codebook"], W["candidate_selector.successor_codebook"]
    N = ids.shape[0]
    prev = torch.cat([torch.full((1, 16), anchor, device=ids.device, dtype=ids.dtype), ids[:-1]])
    wgt = (pred[prev.long()].float() * hp.float()[:, None, :]).to(B16).float()  # [N][16 p][256]
    return unary.float()[:, None, :] + torch.einsum("tpr,tcr->tpc", wgt, succ[ids.long()].float())


def walk(S, ids):  # greedy walk (gumbel_noised_argmax at T 0: the first maximum)
    prev, out = 0, []
    for t in range(S.shape[0]):
        c = int(torch.argmax(S[t, prev]))
        out.append(int(ids[t, c]))
        prev = c
    return out


def load_ref(dev):
    from safetensors import safe_open
    W = {}
    with safe_open(os.path.join(a.draft, "model.safetensors"), framework="pt", device=dev) as f:
        for k in f.keys():
            W[k] = f.get_tensor(k)
    ix = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(a.model, ix["lm_head.weight"]), framework="pt", device=dev) as f:
        w = f.get_tensor("lm_head.weight")
        sc = f.get_tensor("lm_head.weight_scale")
    head = torch.empty(w.shape, dtype=B16, device=dev)
    for i in range(0, w.shape[0], 16384):  # exact (e4m3 · 2^k)
        wf = w[i:i + 16384].view(torch.float8_e4m3fn).float()
        head[i:i + 16384] = (wf * torch.pow(2.0, sc[i:i + 16384].float() - 127.0).repeat_interleave(32, -1)).to(B16)
    del w, sc
    with safe_open(os.path.join(a.model, ix["model.language_model.embed_tokens.weight"]), framework="pt",
                   device="cpu") as f:
        emb = f.get_slice("model.language_model.embed_tokens.weight")
        rows = lambda ids: torch.stack([emb[i:i + 1][0] for i in ids]).to(dev)  # noqa: E731
        mask_row = rows([154856])
    return W, head, rows, mask_row


def check():
    N, AUXL = 7, (6, 15, 25, 34, 43)
    E = engine(2, 8192, N, "dflash")
    E.patch("dflash_rule", False)  # (P3303 off: every round keeps the whole block — the reference comparison's form)
    ids = prompt_ids()
    n = len(ids)
    say(f"[check] prompt {n} tokens · drafter {E.drafter()} · drafts {N}")
    E.set_taps(True)
    lg = prefill(E, 0, ids)
    aux = E.dfl_t("aux", rows=n)
    taps = E.taps()
    E.set_taps(False)
    worst = 0.0
    for i, L in enumerate(AUXL):  # aux slot i == bf16(mean of the 4 streams of R entering layer L)
        t = taps[f"L{L}.attn.res"]
        m = (t.float().view(n, 4, 4096).sum(1) * 0.25).to(B16)
        worst = max(worst, (m.float() - aux.view(n, 5, 4096)[:, i].float()).abs().max().item())
    del taps
    say(f"[check] aux rows vs mean of the mHC streams entering layers {AUXL}: max |diff| {worst:.3g} "
        f"({'bitwise' if worst == 0 else 'DIFFERENT'})")
    first = int(torch.argmax(lg[0]))
    E.dfl_head(False)  # the target's MXFP8 head (the reference dequantizes it exactly)
    tok = E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0)
    drafts = list(E.spec_drafts(0))
    out_e = E.dfl_t("out", 1, N)
    ids_e, un_e, sc_e = E.dfl_t("ids", 1, N), E.dfl_t("unary", 1, N), E.dfl_t("scores", 1, N)
    E.dfl_head(True)
    say(f"[check] first token {tok} (argmax {first}) · engine drafts {drafts} · draft {E.dfl_ms():.2f} ms")
    if R0:
        W, head, rows, mask_row = load_ref("cuda")
        emb = torch.cat([rows([tok]), mask_row.expand(N, -1)])
        out_r, lg_r, hp_r = reference(W, head, emb, aux, list(range(n)), tok, n, N)
        d = (out_e.float() - out_r.float())
        cos = torch.nn.functional.cosine_similarity(out_e.float(), out_r.float(), dim=-1)
        say(f"[check] block final hidden [{N + 1}][4096]: max |diff| {d.abs().max().item():.4g} (max |ref| "
            f"{out_r.float().abs().max().item():.3g}), rel L2 {(d.norm() / out_r.float().norm()).item():.3g}, cos min "
            f"{cos.min().item():.6f}")
        v_r, i_r = torch.topk(lg_r, 16, -1)
        ov = [len(set(ids_e[t].tolist()) & set(i_r[t].tolist())) for t in range(N)]
        lr = lg_r.gather(1, ids_e.long())  # the reference logits at the engine's candidates
        du = (un_e - lr).abs().max().item()
        top1 = sum(int(ids_e[t, 0]) == int(i_r[t, 0]) for t in range(N))
        say(f"[check] candidates: top-16 overlap per row {ov} · top-1 equal {top1}/{N} · logits at the engine's "
            f"candidates max |diff| {du:.4g} (logit scale {v_r.abs().max().item():.3g})")
        S_r = edges_ref(W, ids_e, un_e, hp_r, tok)  # the reference selector on the engine's candidates
        ds = (sc_e - S_r).abs().max().item()
        w_e, w_r = walk(sc_e, ids_e), walk(S_r, ids_e)
        S_rr = edges_ref(W, i_r.int(), v_r, hp_r, tok)
        w_rr = walk(S_rr, i_r)
        say(f"[check] selector scores max |diff| {ds:.4g} (scale {S_r.abs().max().item():.3g}) · walk: engine "
            f"{w_e} · reference on the engine's candidates {w_r} · reference end to end {w_rr} · drafts == walk "
            f"{drafts == w_e}")
        del W, head
        torch.cuda.empty_cache()
    # greedy rounds with DFlash2 drafting == plain decoding
    T = 48
    spec = [tok]
    rounds = 0
    while len(spec) < T:
        spec += E.spec_round([0], True)[0]
        rounds += 1
    st = E.spec_stats(True)
    lg = prefill(E, 1, ids)
    t1 = int(torch.argmax(lg[0]))
    plain, p = [t1], n
    while len(plain) < T:
        plain.append(E.run(iface.DECODE, [plain[-1]], [p], [1], [0, 1], [0.0], [0], [1.0], [0.0], [0], [p], [1.0],
                           [0.0], [0.0])[0])
        p += 1
    same = spec[:T] == plain[:T]
    k = next((i for i in range(T) if spec[i] != plain[i]), T)
    say(f"[check] greedy {T} tokens: DFlash2 rounds {rounds} (accepted {st['accepted']:.0f} of {st['verified']:.0f} "
        f"drafts) == plain decoding: {same}" + ("" if same else f" (first difference at {k}: {spec[k]} vs {plain[k]})"))
    # P3303 dflash_rule: the same prompt with the stopping rule cutting each round's drafts == plain decoding too
    E.patch("dflash_rule", True)
    prefill(E, 0, ids)
    spec, ks = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0)], []
    E.spec_stats(True)
    while len(spec) < T:
        ks.append(len(E.spec_drafts(0)))
        spec += E.spec_round([0], True)[0]
    st = E.spec_stats(True)
    same = spec[:T] == plain[:T]
    say(f"[check] greedy {T} tokens, P3303 rule: {len(ks)} rounds, drafts verified a round {'/'.join(map(str, ks))} "
        f"(accepted {st['accepted']:.0f} of {st['verified']:.0f}) == plain decoding: {same}")
    E.close()


def gen(E, ids, c, T, tp, per, seed0):
    """c streams from the prompt, all of them every round until one reaches per tokens (or an end token): per stream
    its rounds' tokens and drafts verified"""
    live, toks, rnds = list(range(c)), {}, {b: [] for b in range(c)}
    for b in live:
        prefill(E, b, ids)
        toks[b] = [E.spec_begin(b, T, seed0 + b, 0, 0, tp, 0.0)]
    done = False
    while not done:
        ks = {b: len(E.spec_drafts(b)) for b in live}
        out = E.spec_round(live, True)
        for b, t in zip(live, out):
            rnds[b].append((list(t), ks[b]))
            cut = next((i + 1 for i, x in enumerate(t) if x in EOS), len(t))
            toks[b] += t[:cut]
            done |= cut < len(t) or len(toks[b]) >= per
    return toks, rnds


def set_variant(E, kind, nd, ad, w4=None):
    if w4 is not None:
        E.dfl_w4(w4)
    E.patch("spec_adapt", bool(ad))
    E.drafter_use(kind, nd)
    return E.spec_rule() if ad else None


def checks(E, ids, T, tp, nd):
    """P684 exactness (module docstring)"""
    N = 64  # greedy: the rule's pieces (greedy drafts = nd) == plain decoding
    set_variant(E, "mtp", nd, True)
    E.spec_rule([], nd)
    g, _ = gen(E, ids, 1, 0.0, tp, N, 201)
    lg = prefill(E, 1, ids)
    plain, p = [int(torch.argmax(lg[0]))], len(ids)
    while len(plain) < N:
        plain.append(E.run(iface.DECODE, [plain[-1]], [p], [1], [0, 1], [0.0], [0], [1.0], [0.0], [0], [p], [1.0],
                           [0.0], [0.0])[0])
        p += 1
    same = g[0][:N] == plain[:N]
    say(f"[check] greedy {N} tokens, P684 pieces ({nd} drafts a round) == plain decoding: {same}")
    for c, per in ((1, 96), (4, 48)):  # T: every threshold 0 (the base's lengths, P684's pieces) == the base
        set_variant(E, "mtp", nd, False)
        tb, rb = gen(E, ids, c, T, tp, per, 301)
        set_variant(E, "mtp", nd, True)
        E.spec_rule([0.0] * 15, nd, 4)
        ta, ra = gen(E, ids, c, T, tp, per, 301)
        ok = all(tb[b] == ta[b] for b in range(c)) and all([x[1] for x in rb[b]] == [x[1] for x in ra[b]]
                                                           for b in range(c))
        say(f"[check] T {T} c {c}: P684 with every threshold 0 ({nd} drafts, pieces) == the base (one graph): "
            f"{'IDENTICAL' if ok else 'DIFFERENT'} ({sum(len(x) for x in tb.values())} tokens)")
    for c, per in ((1, 160),):  # T: the rule (2 drafts at most) vs the base's 2: equal until a length differs
        set_variant(E, "mtp", 2, False)
        tb, rb = gen(E, ids, c, T, tp, per, 401)
        set_variant(E, "mtp", 2, True)
        ta, ra = gen(E, ids, c, T, tp, per, 401)
        msg = []
        for b in range(c):
            n = min(len(rb[b]), len(ra[b]))
            f = next((i for i in range(n) if ra[b][i][1] != rb[b][i][1]), n)
            eq = all(ra[b][i][0] == rb[b][i][0] for i in range(f))
            after = next((i for i in range(f, n) if ra[b][i][0] != rb[b][i][0]), n)
            msg.append(f"stream {b}: first other length at round {f} of {n} ({sum(len(x[0]) for x in rb[b]) / n:.2f} "
                       f"tokens a round) · rounds before it {'identical' if eq else 'DIFFERENT'} (tokens first differ "
                       f"at round {after})")
        say(f"[check] T {T} c {c} rule vs base (2 drafts): " + " | ".join(msg))


def speed():
    vs = []
    for v in a.variants.split(";"):
        name, _, spec = v.partition("=")
        f = spec.split(":")
        vs.append((name, f[0], int(f[1]), "w4" in f[2:], "a" in f[2:]))
    S, ctx = 4, 8192
    dfl = any(v[1] == "dflash" for v in vs)
    mnd = a.mtp_nd or max([v[2] for v in vs if v[1] == "mtp"] + [2])
    E = engine(S, ctx, mnd, "both" if dfl else "mtp")  # MTP with mnd drafts (variants: its first n)
    w4 = dfl and E.patch_on("dflash_w4")
    vs = [v for v in vs if not v[3] or w4]
    mem = E.mem_free()
    mm = E.mtp_mem()
    dm = E.dfl_mem() if dfl else [0.0, 0.0]
    say(f"[mem] MemFree rank0/rank1 {mem[0]:.1f}/{mem[1]:.1f} GiB · drafter weights a rank: DFlash2 "
        f"{dm[0] / 2**30:.2f} GiB (+ work {dm[1] / 2**30:.2f}), MTP {mm[0] / 2**30:.2f} GiB (+ work {mm[1] / 2**30:.2f})")
    gen_cfg = json.load(open(os.path.join(a.model, "generation_config.json")))
    T, tp = float(gen_cfg.get("temperature", 1.0)), float(gen_cfg.get("top_p", 1.0))
    T = a.temp if a.temp >= 0 else T
    ids = prompt_ids()
    say(f"[speed] prompt {len(ids)} tokens · T {T} top_p {tp} · MTP init {mnd} drafts · variants {[v[0] for v in vs]}")
    if any(v[4] for v in vs):
        checks(E, ids, T, tp, mnd)
    if dfl:
        # the aux rows of a prompt chunk in prefill lanes + SP (P260 / P261: each rank its half, gathered at the step
        # end) == the eager step's (taps force eager)
        lng = prompt_ids(6)
        E.set_taps(True)
        prefill(E, 0, lng)
        ae = E.dfl_t("aux", rows=len(lng))
        E.set_taps(False)
        prefill(E, 0, lng)
        al = E.dfl_t("aux", rows=len(lng))
        say(f"[speed] aux rows of a {len(lng)}-row prompt chunk, lanes + SP vs eager: {E.info()} · "
            f"{'bitwise' if torch.equal(ae, al) else 'DIFFERENT'}")
    table, got = [], {}
    for name, kind, nd, q4, ad in vs:
        rule = set_variant(E, kind, nd, ad, q4 if kind == "dflash" and w4 else None)
        if rule:
            say(f"[speed] {name}: P684 rule in rounds of ≤ {int(rule[1])} sequences, else (and greedy) {int(rule[0])} "
                f"drafts · thresholds t2… {' '.join(f'{x:.3f}' for x in rule[2:nd + 1])}")
        for c in (1, 4):
            per = a.tokens // c
            toks, live = {}, list(range(c))
            for b in live:
                prefill(E, b, ids)
                toks[b] = [E.spec_begin(b, T, 1 + b, 0, 0, tp, 0.0)]
            E.spec_stats(True)
            hist = [0] * (nd + 1)
            walls, emit, warm = [], 0, 8  # (the first rounds capture the verify / draft shapes: not timed)
            r, t_all, done, kver = 0, 0.0, False, [0] * (nd + 1)
            while not done:  # all c streams every round, until one reaches its budget (or an end token)
                ks = [len(E.spec_drafts(b)) for b in live]
                t0 = time.perf_counter()
                out = E.spec_round(live, True)
                w = (time.perf_counter() - t0) * 1e3
                r += 1
                if r == warm:
                    E.spec_stats(True)
                for i, (b, t) in enumerate(zip(live, out)):
                    hist[min(len(t) - 1, nd)] += 1
                    cut = next((j + 1 for j, x in enumerate(t) if x in EOS), len(t))
                    toks[b] += t[:cut]
                    if r > warm:
                        emit += len(t)
                        kver[min(ks[i], nd)] += 1
                    done |= cut < len(t) or len(toks[b]) >= per or t[cut - 1] in EOS
                if r > warm:
                    walls.append(w)
                    t_all += w
            st = E.spec_stats(True)
            got[(name, c)] = toks
            sr = sum(hist)
            acc = [sum(hist[i:]) / sr for i in range(1, nd + 1)]
            mean_acc = sum(i * hist[i] for i in range(nd + 1)) / sr
            R = max(1, st["rounds"])
            row = dict(var=name, c=c, rounds=r, wall=statistics.mean(walls) if walls else 0.0,
                       med=statistics.median(walls) if walls else 0.0, tps=emit / t_all * 1e3 if t_all else 0.0,
                       tok=1 + mean_acc, acc=acc, verify=st["ms_verify"] / R, draft=st["ms_draft"] / R,
                       rows=st["rows"] / R, total=sum(len(x) for x in toks.values()),
                       kv=sum(i * x for i, x in enumerate(kver)) / max(1, sum(kver)))
            table.append(row)
            if kind == "dflash" and c == 1:  # where the drafting goes (synchronized stages, 3 rounds)
                E.sync_mode(2)
                E.prof()
                for _ in range(3):
                    E.spec_round([0], True)
                E.sync()
                pr = E.prof()
                E.sync_mode(0)
                dr = {}
                for what, line, ms, cnt in pr:
                    if what.startswith("dfl."):
                        dr[what] = dr.get(what, 0.0) + ms / 3
                say(f"[draft] {name} c 1 (synchronized, sum {sum(dr.values()):.2f} ms): " +
                    " · ".join(f"{k} {v:.3f}" for k, v in dr.items()))
            say(f"[round] {name} c {c}: {r} rounds ({row['total']} tokens) · round wall mean {row['wall']:.2f} median "
                f"{row['med']:.2f} ms (verify {row['verify']:.2f} · draft {row['draft']:.2f}, {row['rows']:.1f} rows) · "
                f"tokens/round/seq {row['tok']:.2f} · {row['tps']:.1f} tok/s (all {c}) · drafts verified a round a "
                f"sequence {row['kv']:.2f} ({' / '.join(str(x) for x in kver)}) · a_i "
                f"{' '.join(f'{x:.3f}' for x in acc)}")
    b2 = next((v[0] for v in vs if v[1] == "mtp" and v[2] == 2 and not v[4]), None)
    for v in vs:
        if v[4] and b2 and (v[0], 4) in got:
            same = got[(v[0], 4)] == got[(b2, 4)]
            say(f"[check] c 4: {v[0]} tokens == {b2}'s: {'IDENTICAL' if same else 'DIFFERENT'}")
    say("[table] variant · c · round ms (mean) · verify · draft · rows · drafts verified · tok/round/seq · tok/s · "
        "a_1 … a_k")
    for x in table:
        say(f"[table] {x['var']} · {x['c']} · {x['wall']:.2f} · {x['verify']:.2f} · {x['draft']:.2f} · {x['rows']:.1f} · "
            f"{x['kv']:.2f} · {x['tok']:.2f} · {x['tps']:.1f} · {' '.join(f'{v:.3f}' for v in x['acc'])}")
    E.close()


# ---- gdr: the chooser at every temperature and round size (P3309 / P3310) -------------------------------------------
LANE_SYS = "Work carefully and give a complete, technically precise answer. Do not mention benchmarking or the request nonce."
LANE_CODE = ("Implement a compact, production-quality Go package for one concurrency-safe token-bucket rate limiter. "
             "Include an injectable clock, AllowN, constructor validation, and table-driven tests using a fake clock. "
             "Return only one implementation code block and one test code block, each with its filename, and no prose. "
             "Keep the complete answer below 1,100 words.")
LANE_PROSE = ("Write a thoughtful internal engineering memo of roughly 700 words. A small team must decide whether to "
              "buy more local AI hardware or improve utilisation of what it owns. Weave cost, latency, reliability and "
              "opportunity cost into one argument.")
LITE_CODE = ("Write a complete Python module implementing an LRU cache class with get, put, delete and resize methods, "
             "full type hints and docstrings, followed by a unittest suite with at least eight tests.")
LITE_PROSE = "Write a thoughtful essay of about 900 words on how cities shape the behavior of the wildlife living inside them."


def render(msgs, effort=None):
    import jinja2
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    tmpl = env.from_string(open(os.path.join(a.model, "chat_template.jinja"), encoding="utf-8").read())
    kw = {"reasoning_effort": effort} if effort else {}
    return tok.encode(tmpl.render(messages=msgs, add_generation_prompt=True, **kw), add_special_tokens=False).ids


def prefill2(E, slot, ids, step=4096):  # (prompt chunks of ≤ step rows — the engine's max rows — then the LAST step)
    E.reset(slot)
    p = 0
    while len(ids) - p > step:
        E.fill(iface.PROMPT, ids[p:p + step], list(range(p, p + step)), [slot], [0, step], [ids[p + step]])
        p += step
    return E.step(iface.LAST, ids[p:], list(range(p, len(ids))), [slot], [0, len(ids) - p], False, [])


def replies(E, specs, ntok, tp):
    """specs (slot, ids, T, seed): each prefilled, its first token, then rounds of all live ones until each has ntok
    tokens (capped as the server's max_tokens) or an end token → tokens per slot, the engine's counters, wall ms"""
    toks, live = {}, []
    for sl, ids, T, sd in specs:
        prefill2(E, sl, ids)
        toks[sl] = [E.spec_begin(sl, T, sd, 0, 0, tp if T > 0 else 1.0, 0.0)]
        live.append(sl)
    E.spec_stats(True)
    wall = 0.0
    while live:
        caps = [max(1, ntok - len(toks[s])) for s in live]
        t0 = time.perf_counter()
        out = E.spec_round(live, True, caps)
        wall += (time.perf_counter() - t0) * 1e3
        nl = []
        for s, t in zip(live, out):
            cut = next((j + 1 for j, x in enumerate(t) if x in EOS), len(t))
            toks[s] += t[:cut]
            if cut == len(t) and len(toks[s]) < ntok:
                nl.append(s)
        live = nl
    return toks, E.spec_stats(True), wall


def line(st, wall):
    r, sq = max(1.0, st["rounds"]), max(1.0, st["seqs"])
    ms = st["ms_verify"] + st["ms_draft"] + st["ms_accept"] + st["ms_commit"]
    return (f"{st['emitted']:.0f} tokens · {st['emitted'] / ms * 1e3:.1f} tok/s (GPU parts; wall {st['emitted'] / wall * 1e3:.1f})"
            f" · seqs a round {sq / r:.2f} · tokens a round a stream {st['emitted'] / sq:.2f} · rows a round "
            f"{st['rows'] / r:.1f} · verify {st['ms_verify'] / r:.1f} + draft {st['ms_draft'] / r:.2f} + accept/commit "
            f"{(st['ms_accept'] + st['ms_commit']) / r:.2f} ms a round · seq-rounds MTP {st['pick_rounds_mtp']:.0f} / "
            f"DFlash2 {st['pick_rounds_dflash']:.0f} (rows {st['pick_rows_mtp']:.0f} / {st['pick_rows_dflash']:.0f}, "
            f"tokens {st['pick_tokens_mtp']:.0f} / {st['pick_tokens_dflash']:.0f}; shared {st['pick_shared_mtp']:.0f} / "
            f"{st['pick_shared_dflash']:.0f}) · probes {st['pick_probes']:.0f} · takeovers {st['pick_takeovers']:.0f}")


def arm(E, every, shared, force=-1):
    E.patch("pick_every", every)
    E.patch("pick_shared", shared)
    E.dfl_force(force)


def gdr():
    S = 8
    E = engine(S, 16384, 7, "mtp")
    if not E.dfl_both():
        say("[gdr] the engine has one drafter (patch dflash2 off, or the DFlash2 files missing) — nothing to test")
        E.close()
        return
    gen_cfg = json.load(open(os.path.join(a.model, "generation_config.json")))
    T1, tp = float(gen_cfg.get("temperature", 1.0)), float(gen_cfg.get("top_p", 1.0))
    nb, n1s, n1g, n4l, n4b = (int(x) for x in a.ntok.split(","))
    doc = open(a.doc, encoding="utf-8").read()[:28000] if a.doc else ""
    lane = lambda task, k=0: render([{"role": "system", "content": LANE_SYS},  # noqa: E731
                                     {"role": "user", "content": task + (f"\n\nRequest nonce: {k}" if k else "")}], "low")
    lite = lambda task, k=0: render([{"role": "user", "content": (f"[{k}] " if k else "") + doc + "\n\n" + task}])  # noqa: E731
    mem = E.mem_free()
    dm, mm = E.dfl_mem(), E.mtp_mem()
    say(f"[gdr] {S} slots · MemFree rank0/rank1 {mem[0]:.1f}/{mem[1]:.1f} GiB · DFlash2 weights {dm[0] / 2**30:.2f} + "
        f"work {dm[1] / 2**30:.2f} GiB · MTP {mm[0] / 2**30:.2f} + {mm[1] / 2**30:.2f} GiB · T {T1} top_p {tp} · "
        f"patches {', '.join(f'{p}={int(E.patch_on(p))}' for p in ('draft_pick', 'pick_every', 'pick_shared', 'spec_adapt', 'spec_greedy', 'dflash_rule'))}")
    parts = a.parts.split(",")
    if "bits" in parts:
        arm(E, True, True)
        P = [lane(LANE_CODE), lane(LANE_PROSE), lane(LANE_CODE, 7), lane(LANE_PROSE, 7)]
        specs = [(0, P[0], 0.0, 11), (1, P[1], 0.0, 12), (2, P[2], T1, 13), (3, P[3], T1, 14)]
        E.dfl_force_slot(0, 1)
        E.dfl_force_slot(2, 1)
        ta, sta, wa = replies(E, specs, nb, tp)
        tra = {s: list(E.pick_trace(s)) for s in range(4)}
        E.dfl_force_slot(0, -1)
        E.dfl_force_slot(2, -1)
        say(f"[bits] run A, 4 in shared rounds: {line(sta, wa)}")
        say("[bits] run A drafters a round (slot: MTP / DFlash2 calls, drafts a call): " + " · ".join(
            f"{s}: {sum(1 for d, _ in tra[s] if d == 0)} / {sum(1 for d, _ in tra[s] if d == 1)}, "
            f"{sum(n for _, n in tra[s]) / max(1, len(tra[s])):.2f}" for s in range(4)))
        for s in (0, 1):  # greedy == plain decoding
            lg = prefill2(E, 4, specs[s][1])
            plain, p = [int(torch.argmax(lg[0]))], len(specs[s][1])
            while len(plain) < len(ta[s]):
                plain.append(E.run(iface.DECODE, [plain[-1]], [p], [4], [0, 1], [0.0], [0], [1.0], [0.0], [0], [p],
                                   [1.0], [0.0], [0.0])[0])
                p += 1
            k = next((i for i in range(len(ta[s])) if ta[s][i] != plain[i]), len(ta[s]))
            say(f"[bits] slot {s} greedy {len(ta[s])} tokens in shared rounds == plain decoding: "
                f"{'IDENTICAL' if k == len(ta[s]) else f'DIFFERENT at {k}'}")
        ok = 0
        for s in range(4):  # each alone, replaying its trace
            E.pick_script(s, [d for d, _ in tra[s]], [n for _, n in tra[s]])
            tb, stb, wb = replies(E, [specs[s]], nb, tp)
            trb = list(E.pick_trace(s))
            k = next((i for i in range(min(len(ta[s]), len(tb[s]))) if ta[s][i] != tb[s][i]), min(len(ta[s]), len(tb[s])))
            same = tb[s] == ta[s] and trb == tra[s]
            ok += same
            say(f"[bits] slot {s} (T {specs[s][2]}) alone replaying run A's {len(tra[s])} draft calls: tokens "
                f"{'IDENTICAL' if tb[s] == ta[s] else f'DIFFERENT at {k} of {len(ta[s])}'} · trace "
                f"{'identical' if trb == tra[s] else 'DIFFERENT'}")
            E.pick_script(s, [], [])
        say(f"[bits] mixed / batched rounds == each alone: {ok} of 4 slots {'PASS' if ok == 4 else 'FAIL'}")
    def arms1(tag, prompts, T, ntok):
        for cname, ids in prompts:
            got = {}
            for an, ev, sh, fo in (("mtp", True, False, 0), ("dflash", True, False, 1), ("base", False, False, -1),
                                   ("new", True, True, -1)):
                if an not in a.b1arms.split(","):
                    continue
                arm(E, ev, sh, fo)
                t, st, w = replies(E, [(0, ids, T, 21)], ntok, tp)
                got[an] = t[0]
                say(f"[{tag}] {cname} {an}: {line(st, w)}")
            if T == 0 and len(got) > 1:
                k0 = next(iter(got))
                say(f"[{tag}] {cname}: greedy tokens equal across arms: "
                    f"{all(got[x] == got[k0] for x in got)} ({len(got[k0])} tokens)")
    if "b1s" in parts:
        arms1("b1s", [("coding", lite(LITE_CODE)), ("prose", lite(LITE_PROSE))], T1, n1s)
    if "b1g" in parts:
        arms1("b1g", [("code", lane(LANE_CODE)), ("prose", lane(LANE_PROSE))], 0.0, n1g)
    if "b4" in parts:
        for cname, mk, T, ntok in (("lane code T0", lambda k: lane(LANE_CODE, k), 0.0, n4l),
                                   ("coding sampled", lambda k: lite(LITE_CODE, k), T1, n4b),
                                   ("prose sampled", lambda k: lite(LITE_PROSE, k), T1, n4b)):
            specs = [(s, mk(s + 1), T, 31 + s) for s in range(4)]
            got = {}
            for an, ev, sh in (("base", False, False), ("new", True, True)):
                if an not in a.b4arms.split(","):
                    continue
                arm(E, ev, sh)
                t, st, w = replies(E, specs, ntok, tp)
                got[an] = t
                say(f"[b4] {cname} {an}: {line(st, w)}")
            if T == 0 and len(got) == 2:
                say(f"[b4] {cname}: greedy tokens base == new: {got['base'] == got['new']}")
    arm(E, False, False)
    E.close()


if a.mode == "check":
    check()
elif a.mode == "gdr":
    gdr()
else:
    speed()
