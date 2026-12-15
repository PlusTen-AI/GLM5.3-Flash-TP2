"""GLM-5.3-Flash reference forward (text only) — the math of docs/model.md in torch, one GB10.

Runs a fixed 64-token chat prompt (prefill, pass 0) and greedy decode passes 1..N (one row each) with incremental
caches (KDA state + conv history, MLA latent rows, indexer pools), then the MTP draft chain (step 0 over the prompt
rows, 4 chained drafts with the shared token list). Formats as the checkpoint labels them: MXFP8 W8A8 (MXFP8
activations), FP8_PB_WO W8A8, decoder experts NVFP4 W4A4 (one global activation scale per layer for gate/up and one
for down, upstream sm12x), MTP experts W4A16. Weights load layer by layer on first use and stay resident (exact bf16
dequant or FP8 + scale); routed experts load per pass on demand (csf scales decoded).
TP2 rounding is emulated (--tp 2): row-parallel partials and per-rank MoE sums are rounded to bf16, then added.

Dumps: <out>/meta.json, pass00.safetensors … passNN.safetensors, mtp.safetensors (keys: docs/model.md "Reference dumps").
usage (dev container): python tools/ref/glm53f_ref.py [--weights /models/GLM-5.3-Flash-FP4-Local] [--out /work/dumps/ref]
       [--decode 8] [--tp 2] [--device cuda] [--layers 45] [--ids 1,2,3]   (--layers/--ids: smoke runs)
       [--experts-decode a16|a4]   (decode passes' decoder experts: a16 = W4A16, NVIDIA's recipe and the engine's
                                    default P4004 moe_dec_a16 — the default; a4 = W4A4, gated with -moe_dec_a16;
                                    meta.json experts_decode, which gate.py checks against the engine)
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm53f_load import (P, Ckpt, expert_scales, lin, lin_fp8_block, mxfp8_act, mxfp8_bf16, nvfp4_act,  # noqa: E402
                         nvfp4_bf16)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")

BF = torch.bfloat16
H, NS = 4096, 4                       # hidden, mHC streams
KH, KD = 64, 128                      # KDA heads × dim
QH, NOPE, VD, LAT = 64, 256, 256, 512  # MLA
IH, ID, POOL, POOL_TOPK = 32, 128, 4, 512
EPS, HC_EPS, SINK = 1e-5, 1e-6, 20
DETAIL = {0, 3, 4, 43, 44}
INV_SQRT128 = 0.08838834764831845


def rmsnorm(x, w, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(BF)


def add_rmsnorm(x, res, w, eps=EPS):
    """vLLM fused_add_rms_norm (CUDA): r = bf16(x + res); out = bf16(r·rsqrt(mean(r²)+eps)·w)."""
    r = (x.float() + res.float()).to(BF)
    return rmsnorm(r, w, eps), r


def silu_clamp_mlp_act(g, u, limit=10.0):
    """dense / shared MLP: bf16(bf16(silu(min(g, L))) · clamp(u, ±L)) (activation_kernels.cu:27-56)."""
    gc = g.float().clamp(max=limit)
    uc = u.float().clamp(-limit, limit)
    s = (gc / (1.0 + torch.exp(-gc))).to(BF).float()
    return (s * uc).to(BF)


def fwht128(x):
    """Walsh–Hadamard butterfly over the last dim (128), strides 1, 2, …, 64 (glm_kpool.py:16-35), unscaled."""
    shp = x.shape
    y = x.reshape(-1, 128)
    s = 1
    while s < 128:
        v = y.view(-1, 128 // (2 * s), 2, s)
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        s *= 2
    return y.view(shp)


def pow2_scale(amax):
    """ue8m0 scale 2^ceil(log2(max(amax, 1e-4) · (1/448))) (upstream kpool_compress.py:101-103, 226-230)."""
    return torch.exp2(torch.ceil(torch.log2(amax.clamp(min=1e-4) * (1.0 / 448.0))))


def e4m3(x):
    """e4m3 round-to-nearest-even of clamp(x, ±448), returned as the exact fp32 values."""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


class Linear:
    """A linear layer in its stored form: exact bf16 weight (bf16 / MXFP8) or FP8_PB_WO (w8 + fp32 block scales)."""

    def __init__(self, ck, name, dev, rows=None):
        w = ck.get(name + ".weight")
        if w.dtype == torch.float8_e4m3fn:
            s = ck.get(name + ".weight_scale")
            if s.dtype == torch.uint8:                                      # MXFP8 → W8A8 (MXFP8 activations)
                self.kind, self.w = "mx", mxfp8_bf16(w.to(dev), s.to(dev))
            else:                                                           # FP8_PB_WO [ob,1,ib,1]
                self.kind, self.w = "fp8b", w.to(dev)
                self.s = s.float().reshape(s.shape[0], s.shape[2]).to(dev)
        else:
            self.kind, self.w = "bf16", w.to(dev).to(BF)

    @staticmethod
    def cat(parts):
        out = object.__new__(Linear)
        out.kind = parts[0].kind
        out.w = torch.cat([p.w for p in parts], 0)
        if out.kind == "fp8b":
            out.s = torch.cat([p.s for p in parts], 0)
        return out

    def __call__(self, x, cols=None):
        w = self.w if cols is None else self.w[:, cols]
        if self.kind == "bf16":
            return lin(x, w)
        if self.kind == "mx":
            return (mxfp8_act(x) @ w.float().t()).to(BF)
        s = self.s if cols is None else self.s[:, cols.start // 128: cols.stop // 128]
        return lin_fp8_block(x, w, s)

    def rowpar(self, x, tp):
        """Row-parallel output: per-rank partial over a K slice, rounded to bf16, then the bf16 all-reduce."""
        k = x.shape[1]
        if tp == 1:
            return self(x)
        h = k // tp
        parts = [self(x[:, r * h:(r + 1) * h], slice(r * h, (r + 1) * h)) for r in range(tp)]
        acc = parts[0].float()
        for p in parts[1:]:
            acc = acc + p.float()
        return acc.to(BF)


class Ref:
    def __init__(self, ck, dev, tp, nlayers, mix="engine", dec_a16=False):
        self.ck, self.dev, self.tp, self.nlayers, self.mix = ck, dev, tp, nlayers, mix
        self.dec_a16, self.decoding = dec_a16, False   # --experts-decode a16 · the pass is a decode pass
        tc = ck.cfg["text_config"]
        self.types = tc["layer_types"]
        self.mlp_types = tc["mlp_layer_types"]
        self.lw = {}          # resident per-layer weights
        self.cache = {}       # per-layer sequence state
        self.g = None
        self.notes = []

    # ---- weights --------------------------------------------------------------------------------------------------
    def get(self, name, dtype=None):
        t = self.ck.get(name, self.dev)
        return t if dtype is None else t.to(dtype)

    def norm_w(self, name):
        w = self.ck.get(name)
        if w.dtype != BF:
            d = (w.float() - w.to(BF).float()).abs().max().item()
            self.notes.append(f"{name}: stored {w.dtype}, official bf16 parameter (max |Δ| {d:.3g})")
        return w.to(BF).to(self.dev)

    def globals(self):
        if self.g is None:
            ck, d = self.ck, self.dev
            self.g = {"embed": self.get(P + "embed_tokens.weight", BF), "norm": self.norm_w(P + "norm.weight"),
                      "lm_head": Linear(ck, "lm_head", d)}
        return self.g

    def layer(self, L):
        if L in self.lw:
            return self.lw[L]
        ck, d, p = self.ck, self.dev, f"{P}layers.{L}."
        t0 = time.time()
        W = {}
        if L < 45:
            for side in ("attn", "ffn"):
                W[f"hc_{side}_fn"] = self.get(p + f"hc_{side}_fn", torch.float32)
                W[f"hc_{side}_base"] = self.get(p + f"hc_{side}_base", torch.float32)
                W[f"hc_{side}_scale"] = self.get(p + f"hc_{side}_scale", torch.float32)
        W["in_norm"] = self.norm_w(p + "input_layernorm.weight")
        W["post_norm"] = self.norm_w(p + "post_attention_layernorm.weight")
        a = p + "self_attn."
        kind = "mla" if L >= 45 else ("kda" if self.types[L] == "linear_attention" else "mla")
        W["kind"] = kind
        if kind == "kda":
            for n in ("q", "k", "v", "o", "b", "f_a", "f_b", "g_a", "g_b"):
                W[n] = Linear(ck, a + n + "_proj", d)
            W["conv"] = torch.cat([self.get(a + f"{n}_conv1d.weight", torch.float32).view(-1, 4)
                                   for n in ("q", "k", "v")], 0)
            W["A_log"] = self.get(a + "A_log", torch.float32).view(-1)
            W["dt_bias"] = self.get(a + "dt_bias", torch.float32).view(KH, KD)
            W["o_norm"] = self.get(a + "o_norm.weight", BF)
        else:
            W["qkv_a"] = Linear.cat([Linear(ck, a + "q_a_proj", d), Linear(ck, a + "kv_a_proj_with_mqa", d)])
            W["q_a_norm"] = self.norm_w(a + "q_a_layernorm.weight")
            W["kv_a_norm"] = self.norm_w(a + "kv_a_layernorm.weight")
            W["q_b"] = Linear(ck, a + "q_b_proj", d)
            kvb = Linear(ck, a + "kv_b_proj", d)                                    # bf16 W_UK/W_UV (MTP: dequant)
            assert kvb.kind in ("bf16", "mx")
            kvb = kvb.w.view(QH, NOPE + VD, LAT)
            W["W_UK"], W["W_UV"] = kvb[:, :NOPE, :].float(), kvb[:, NOPE:, :].float()   # [h, p, l]
            W["o"] = Linear(ck, a + "o_proj", d)
            i = a + "indexer."
            W["i_wq"] = Linear(ck, i + "wq_b", d)
            W["i_wk"] = Linear(ck, i + "wk", d)
            W["i_wp"] = Linear(ck, i + "weights_proj", d).w.float()                    # fp32 projection
            W["i_kn_w"] = self.get(i + "k_norm.weight", torch.float32)
            W["i_kn_b"] = self.get(i + "k_norm.bias", torch.float32)
            W["i_gate"] = self.get(i + "index_kpool_compress_gate", BF)
            W["i_ape"] = self.get(i + "index_kpool_compress_ape", BF)
        m = p + "mlp."
        moe = L >= 45 or self.mlp_types[L] == "sparse"
        W["moe"] = moe
        if moe:
            W["gate"] = self.get(m + "gate.weight", BF)
            W["bias"] = self.get(m + "gate.e_score_correction_bias", torch.float32)
            for n in ("gate", "up", "down"):
                W["sh_" + n] = Linear(ck, m + f"shared_experts.{n}_proj", d)
            if L < 45:                                                                 # NVFP4 W4A4 global scales
                isc = lambda e, n: ck.get(f"{m}experts.{e}.{n}_proj.input_scale").float()
                W["a13"] = torch.stack([torch.maximum(isc(e, "gate"), isc(e, "up")) for e in range(288)]).max()
                W["a2"] = torch.stack([isc(e, "down") for e in range(288)]).max()
        else:
            for n in ("gate", "up", "down"):
                W["mlp_" + n] = Linear(ck, m + f"{n}_proj", d)
        if L == 45:
            W["enorm"] = self.norm_w(p + "enorm.weight")
            W["hnorm"] = self.norm_w(p + "hnorm.weight")
            W["eh"] = Linear(ck, p + "eh_proj", d)
            W["sh_norm"] = self.norm_w(p + "shared_head.norm.weight")
        self.lw[L] = W
        print(f"[ref] {time.strftime('%H:%M:%S')} layer {L:2d} {kind}/{'moe' if moe else 'dense'} loaded {time.time() - t0:.1f}s", flush=True)
        return W

    def expert(self, L, e):
        p = f"{P}layers.{L}.mlp.experts.{e}."
        out = {}
        for n, (rows, cols) in (("gate", (2048, 4096 // 16)), ("up", (2048, 4096 // 16)), ("down", (4096, 2048 // 16))):
            q = p + n + "_proj"
            packed = self.ck.get(q + ".weight", self.dev)
            sc = expert_scales(self.ck, q, rows, cols, self.dev)
            out[n] = nvfp4_bf16(packed, sc, self.dev)
            out[n + "_gs"] = self.ck.get(q + ".weight_scale_2").float().item()
        return out

    # ---- mHC ------------------------------------------------------------------------------------------------------
    @staticmethod
    def mhc_pre(R, fn, base, scale, w, Rmix=None):
        """Rmix: fp32 streams the mixer reads (None = the stored bf16 R)."""
        T = R.shape[0]
        x = (R if Rmix is None else Rmix).reshape(T, NS * H).float()
        mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
        pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + HC_EPS
        post = torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8]) * 2.0
        comb = mixes[:, 8:].view(T, 4, 4) * scale[2] + base[8:].view(1, 4, 4)
        comb = torch.softmax(comb, dim=-1) + HC_EPS
        comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
        for _ in range(SINK - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + HC_EPS)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
        y = (pre.unsqueeze(-1) * R.float()).sum(dim=1)
        inp = (y.to(BF).float() * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS) * w.float()).to(BF)
        return post, comb, inp

    @staticmethod
    def mhc_post(out, R, post, comb):
        """returns (bf16 R', the unrounded fp32 sum)."""
        r = post.unsqueeze(-1) * out.float().unsqueeze(1) + (comb.unsqueeze(-1) * R.float().unsqueeze(2)).sum(dim=1)
        return r.to(BF), r

    # ---- KDA ------------------------------------------------------------------------------------------------------
    def kda(self, L, W, x, D, det):
        T = x.shape[0]
        c = self.cache.setdefault(L, {"S": torch.zeros(KH, KD, KD, device=self.dev),
                                      "hist": torch.zeros(3, 3 * KH * KD, dtype=BF, device=self.dev)})
        q, k, v = W["q"](x), W["k"](x), W["v"](x)
        beta_raw = W["b"](x)
        g_raw = W["f_b"](W["f_a"](x))
        g2 = W["g_b"](W["g_a"](x))
        seq = torch.cat([c["hist"], torch.cat([q, k, v], -1)], 0).float()             # [3+T, 3·8192]
        acc = sum(W["conv"][:, j].unsqueeze(0) * seq[j:j + T] for j in range(4))
        u = (acc / (1.0 + torch.exp(-acc))).to(BF)                                     # silu, bf16
        c["hist"] = torch.cat([c["hist"], torch.cat([q, k, v], -1)], 0)[-3:].contiguous()
        uq, uk, uv = (t.view(T, KH, KD).float() for t in u.split(KH * KD, -1))
        a = torch.exp(W["A_log"]).view(KH, 1)
        S = c["S"]
        outs = []
        for t in range(T):
            qn = uq[t] / torch.sqrt(uq[t].square().sum(-1, keepdim=True) + 1e-6) * (KD ** -0.5)
            kn = uk[t] / torch.sqrt(uk[t].square().sum(-1, keepdim=True) + 1e-6)
            g = -5.0 * torch.sigmoid(a * (g_raw[t].view(KH, KD).float() + W["dt_bias"]))
            beta = torch.sigmoid(beta_raw[t].float()).view(KH, 1)
            S = S * torch.exp(g).unsqueeze(1)                                           # S[h, v, k] · exp(g[h, k])
            vp = beta * (uv[t] - (S @ kn.unsqueeze(-1)).squeeze(-1))
            S = S + vp.unsqueeze(-1) * kn.unsqueeze(1)
            outs.append((S @ qn.unsqueeze(-1)).squeeze(-1))
        c["S"] = S
        o = torch.stack(outs).to(BF)                                                    # [T, 64, 128]
        of = o.float()
        y = (of * torch.rsqrt(of.square().mean(-1, keepdim=True) + EPS) * W["o_norm"].float()
             * torch.sigmoid(g2.view(T, KH, KD).float())).to(BF).view(T, KH * KD)
        out = W["o"].rowpar(y, self.tp)
        if det:
            pre = f"L{L}.kda."
            D.update({pre + "q": q, pre + "k": k, pre + "v": v, pre + "beta_raw": beta_raw, pre + "g_raw": g_raw,
                      pre + "g2": g2, pre + "conv": u, pre + "core": o, pre + "y": y, pre + "S": S})
        return out

    # ---- DSA: indexer + absorbed sparse MLA -----------------------------------------------------------------------
    def indexer(self, L, W, c, x, q_c, pos, D, det):
        T = x.shape[0]
        qi = W["i_wq"](q_c).view(T, IH, ID)
        kr = lin(x, W["i_wk"].w)                                                     # bf16 GEMM (upstream wk_weights_proj)
        k = F.layer_norm(kr.float(), (ID,), W["i_kn_w"], W["i_kn_b"], 1e-6).to(BF)
        gate = lin(x, W["i_gate"])
        wts = x.float() @ W["i_wp"].t()
        z = (fwht128(qi.float()) * INV_SQRT128).to(BF).float()
        sq = pow2_scale(z.abs().amax(-1))                                               # [T, 32]
        q8 = e4m3(z / sq.unsqueeze(-1))
        w = wts * sq
        w = w * ((ID * IH) ** -0.5)
        for t in range(T):                                                              # pools completed by this pass
            c["ik"].append(k[t])
            c["ig"].append(gate[t])
            P_ = int(pos[t])
            if P_ % POOL == POOL - 1:
                ks = torch.stack(c["ik"][-POOL:]).float()
                gs = torch.stack(c["ig"][-POOL:]).float() + W["i_ape"].float()
                mx = gs.max(0).values
                num = torch.zeros(ID, device=self.dev)
                den = torch.zeros(ID, device=self.dev)
                for j in range(POOL):
                    wj = torch.exp(gs[j] - mx)
                    num = num + ks[j] * wj
                    den = den + wj
                pooled = num / den.clamp(min=1e-20)
                zk = (fwht128(pooled.to(BF).float()) * INV_SQRT128).to(BF).float()
                sk = pow2_scale(zk.abs().amax())
                c["pk8"].append(e4m3(zk / sk))
                c["psk"].append(sk)
        sels, logit_rows = [], []
        for t in range(T):
            P_ = int(pos[t])
            npool = (P_ + 1) // POOL
            if npool:
                k8 = torch.stack(c["pk8"][:npool]).float()                              # [npool, 128]
                sk = torch.stack(c["psk"][:npool])
                dots = torch.relu(q8[t].float() @ k8.t())                               # [32, npool]
                logit = (dots * w[t].unsqueeze(1)).sum(0) * sk
                order = torch.argsort(logit, descending=True, stable=True)[:POOL_TOPK]
                pools = torch.sort(order).values
                toks = (pools.unsqueeze(1) * POOL + torch.arange(POOL, device=self.dev)).view(-1)
            else:
                logit = torch.zeros(0, device=self.dev)
                toks = torch.zeros(0, dtype=torch.long, device=self.dev)
            tail = torch.arange(npool * POOL, P_ + 1, device=self.dev)
            sels.append(torch.cat([toks, tail]))
            logit_rows.append(logit)
        if det:
            pre = f"L{L}.idx."
            npm = max(1, max(r.numel() for r in logit_rows))
            lg = torch.full((T, npm), float("-inf"), device=self.dev)
            for t, r in enumerate(logit_rows):
                lg[t, :r.numel()] = r
            D.update({pre + "q8": q8, pre + "sq": sq, pre + "w": w, pre + "k": k, pre + "gate": gate,
                      pre + "logits": lg, pre + "nsel": torch.tensor([s.numel() for s in sels])})
            if c["pk8"]:
                D[pre + "pool_k8"] = torch.stack(c["pk8"])
                D[pre + "pool_sk"] = torch.stack(c["psk"])
        return sels

    def mla(self, L, W, x, pos, D, det, share=None):
        T = x.shape[0]
        c = self.cache.setdefault(L, {"lat": [], "ik": [], "ig": [], "pk8": [], "psk": []})
        qkv = W["qkv_a"](x)
        q_c = rmsnorm(qkv[:, :1536], W["q_a_norm"])
        lat = rmsnorm(qkv[:, 1536:], W["kv_a_norm"])
        q = W["q_b"](q_c).view(T, QH, NOPE)
        if share is None:
            sels = self.indexer(L, W, c, x, q_c, pos, D, det)
        else:                                                                           # MTP draft k ≥ 1
            for t in range(T):
                c["ik"].append(torch.zeros(ID, dtype=BF, device=self.dev))              # tail not advanced (restored)
                c["ig"].append(torch.zeros(ID, dtype=BF, device=self.dev))
            sels = [share] * T
        c["lat"].extend(lat.unbind(0))
        C_all = torch.stack(c["lat"])
        qt = torch.einsum("thp,hpl->thl", q.float(), W["W_UK"]).to(BF)                 # [T, 64, 512]
        o = []
        for t in range(T):
            Cs = C_all[sels[t]].float()
            s = (qt[t].float() @ Cs.t()) / 16.0
            p = torch.softmax(s, dim=-1)
            o.append((p @ Cs).to(BF))
        o = torch.stack(o)                                                               # [T, 64, 512]
        v = torch.einsum("thl,hpl->thp", o.float(), W["W_UV"]).to(BF).reshape(T, QH * VD)
        out = W["o"].rowpar(v, self.tp)
        if det:
            pre = f"L{L}.mla."
            D.update({pre + "q_c": q_c, pre + "lat": lat, pre + "q": q, pre + "q_lat": qt, pre + "o_lat": o,
                      pre + "v": v})
        return out, sels

    # ---- MLP / MoE ------------------------------------------------------------------------------------------------
    def dense(self, L, W, x, pre_g, pre_u, pre_d):
        tp = self.tp
        n = pre_g.w.shape[0]
        h = n // tp
        parts = []
        for r in range(tp):
            rows = slice(r * h, (r + 1) * h)
            g, u = self._rows(pre_g, x, rows), self._rows(pre_u, x, rows)
            a = silu_clamp_mlp_act(g, u)
            parts.append(pre_d(a, rows))
        return parts

    @staticmethod
    def _rows(linr, x, rows):
        sub = object.__new__(Linear)
        sub.kind = linr.kind
        sub.w = linr.w[rows]
        if linr.kind == "fp8b":
            assert rows.start % 128 == 0 and rows.stop % 128 == 0
            sub.s = linr.s[rows.start // 128: rows.stop // 128]
        return sub(x)

    def moe(self, L, W, x, D):
        T = x.shape[0]
        tp = self.tp
        logits = x.float() @ W["gate"].float().t()
        s = 1.0 / (1.0 + torch.exp(-logits))
        choice = s + W["bias"]
        ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :8]
        ws = s.gather(1, ids)
        ssum = ws[:, 0].clone()
        for kk in range(1, 8):
            ssum = ssum + ws[:, kk]
        w = ws * (2.5 / ssum).unsqueeze(1)
        hi = 2048 // tp
        Y = torch.zeros(tp, T, 8, H, dtype=BF, device=self.dev)
        # decoder experts NVFP4 (W4A4); MTP experts W4A16_NVFP4; --experts-decode a16: the decoder experts of decode
        # passes W4A16 too (NVIDIA's recipe: b12x W4A16 for every row but prompt rows — docs/model.md)
        w4a4 = L < 45 and not (self.dec_a16 and self.decoding)
        if w4a4:
            a13, a2 = W["a13"].to(self.dev), W["a2"].to(self.dev)
            G1, G2 = 1.0 / a13, 1.0 / a2
            xq = nvfp4_act(x, G1)                        # one quantization per token for all its experts
        for e in torch.unique(ids).tolist():
            tk = (ids == e).nonzero()
            rows, ks = tk[:, 0], tk[:, 1]
            xe = xq[rows] if w4a4 else x[rows].float()
            E = self.expert(L, e)
            if E["gate_gs"] != E["up_gs"]:
                assert L == 45, (L, e)                   # csf layers: official requires equal gate/up scales
                self.notes.append(f"L{L} expert {e}: gate/up weight_scale_2 differ ({E['gate_gs']} vs {E['up_gs']})")
            for r in range(tp):
                sl = slice(r * hi, (r + 1) * hi)
                if w4a4:
                    al_g = torch.tensor(E["gate_gs"], device=self.dev) * a13
                    al_u = torch.tensor(E["up_gs"], device=self.dev) * a13
                    al_d = torch.tensor(E["down_gs"], device=self.dev) * a2
                else:
                    al_g, al_u, al_d = E["gate_gs"], E["up_gs"], E["down_gs"]
                g = al_g * (xe @ E["gate"][sl].float().t())
                u = al_u * (xe @ E["up"][sl].float().t())
                gc = g.clamp(max=10.0)
                a = (gc / (1.0 + torch.exp(-gc)) * u.clamp(-10.0, 10.0)).to(BF)
                ad = nvfp4_act(a, G2) if w4a4 else a.float()
                y = (al_d * (ad @ E["down"][:, sl].float().t())).to(BF)
                Y[r, rows, ks] = y
            del E
        sh = self.dense(L, W, x, W["sh_gate"], W["sh_up"], lambda a, rows: W["sh_down"](a, rows))
        rank = []
        for r in range(tp):
            acc = Y[r, :, 0].float() * w[:, 0:1]
            for kk in range(1, 8):
                acc = acc + Y[r, :, kk].float() * w[:, kk:kk + 1]
            rank.append((sh[r].float() + acc.to(BF).float()).to(BF))
        out = rank[0].float()
        for rr in rank[1:]:
            out = out + rr.float()
        out = out.to(BF)
        pre = f"L{L}.moe."
        D.update({pre + "logits": logits, pre + "ids": ids.to(torch.int32), pre + "w": w})
        if w4a4:
            D.update({pre + "a13": a13, pre + "a2": a2})
        if L in DETAIL or L == 45:
            D[pre + "routed_r0"] = Y[0].float().mul(w.unsqueeze(-1)).sum(1).to(BF)
            D[pre + "shared_r0"] = sh[0]
        return out

    def ffn(self, L, W, x, D):
        if W["moe"]:
            return self.moe(L, W, x, D)
        parts = self.dense(L, W, x, W["mlp_gate"], W["mlp_up"], lambda a, rows: W["mlp_down"](a, rows))
        acc = parts[0].float()
        for p_ in parts[1:]:
            acc = acc + p_.float()
        return acc.to(BF)

    # ---- full model -----------------------------------------------------------------------------------------------
    def forward(self, tokens, pos, D, decode):
        """decode: mixer policy of a decode/verify step (--mhc-mix engine: unrounded fp32 post sum; prefill and
        --mhc-mix bf16: the stored bf16 streams)."""
        g = self.globals()
        self.decoding = decode
        e = g["embed"][tokens]
        D["tokens"], D["positions"], D["embed"] = tokens, pos, e
        R = e.unsqueeze(1).expand(-1, NS, -1).contiguous()
        fp32_mix = decode and self.mix == "engine"
        Rf = None
        for L in range(self.nlayers):
            W = self.layer(L)
            det = L in DETAIL
            pa, ca, a_in = self.mhc_pre(R, W["hc_attn_fn"], W["hc_attn_base"], W["hc_attn_scale"], W["in_norm"],
                                        Rf if fp32_mix else None)
            if W["kind"] == "kda":
                a_out = self.kda(L, W, a_in, D, det)
            else:
                a_out, _ = self.mla(L, W, a_in, pos, D, det)
            D.update({f"L{L}.attn.res": R, f"L{L}.attn.post": pa, f"L{L}.attn.comb": ca, f"L{L}.attn.in": a_in,
                      f"L{L}.attn.out": a_out})
            R, Rf = self.mhc_post(a_out, R, pa, ca)
            pf, cf, f_in = self.mhc_pre(R, W["hc_ffn_fn"], W["hc_ffn_base"], W["hc_ffn_scale"], W["post_norm"],
                                        Rf if fp32_mix else None)
            f_out = self.ffn(L, W, f_in, D)
            D.update({f"L{L}.ffn.res": R, f"L{L}.ffn.post": pf, f"L{L}.ffn.comb": cf, f"L{L}.ffn.in": f_in,
                      f"L{L}.ffn.out": f_out})
            R, Rf = self.mhc_post(f_out, R, pf, cf)
        h = R.float().mean(dim=1).to(BF)
        hn = rmsnorm(h, g["norm"])
        logits = g["lm_head"](hn)
        D.update({"final.res": R, "final.h": h, "final.norm": hn, "logits": logits.float()})
        return hn, logits

    def mtp(self, tokens, pos, hprev, D, share=None):
        """MTP layer 45 (no mHC): u = eh_proj([enorm(e) ‖ hnorm(h)]); pre-norm DSA + MoE; shared_head norm."""
        g = self.globals()
        W = self.layer(45)
        e = g["embed"][tokens]
        e = torch.where((pos == 0).unsqueeze(-1), torch.zeros_like(e), e)    # upstream fused_eh_norm: zero at pos 0
        u = W["eh"](torch.cat([rmsnorm(e, W["enorm"]), rmsnorm(hprev, W["hnorm"])], -1))
        a, sels = self.mla(45, W, rmsnorm(u, W["in_norm"]), pos, D, True, share)
        hm, r = add_rmsnorm(a, u, W["post_norm"])
        m = self.moe(45, W, hm, D)
        gout, r2 = add_rmsnorm(m, r, W["sh_norm"])
        logits = g["lm_head"](gout)
        D.update({"mtp.e": e, "mtp.u": u, "mtp.attn": a, "mtp.r": r, "mtp.moe": m, "mtp.g": gout,
                  "mtp.logits": logits.float()})
        return gout, logits, sels


def greedy(logits_row):
    return int(torch.argmax(logits_row.float()))           # bf16 logits; first index of the max


def chat_prompt(root, n_tokens):
    """The fixed prompt: the checkpoint's chat template around a user text, cut at a word boundary to n tokens."""
    import jinja2
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(root, "tokenizer.json"))
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    tmpl = env.from_string(open(os.path.join(root, "chat_template.jinja")).read())
    words = ("Please explain in plain words why the sky looks blue during the day but turns red and orange at "
             "sunset, and say what this tells us about how sunlight is scattered by the air. Keep the answer short, "
             "friendly and clear for a curious child of about ten years old who likes science and asks many "
             "questions about the world every single day at home and at school").split()
    for k in range(1, len(words) + 1):
        text = tmpl.render(messages=[{"role": "user", "content": " ".join(words[:k])}], add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) == n_tokens:
            return tok, text, ids
        if len(ids) > n_tokens:
            break
    raise SystemExit(f"no word-boundary cut gives exactly {n_tokens} tokens")


def cpu(D):
    out = {}
    for k, v in D.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().to("cpu").contiguous()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/models/GLM-5.3-Flash-FP4-Local")
    ap.add_argument("--out", default="/work/dumps/ref")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--mtp", type=int, default=5, help="draft chain length (0 = skip)")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", type=int, default=45)
    ap.add_argument("--mhc-mix", choices=("engine", "bf16"), default="engine",
                    help="engine: decode steps mix from the unrounded fp32 post sum, prefill from bf16 R' (what "
                         "upstream's tilelang path does at M<=32 / M>32 for these passes); bf16: bf16 R' always")
    ap.add_argument("--ids", default="", help="comma token ids instead of the chat prompt (smoke runs)")
    ap.add_argument("--experts-decode", choices=("a4", "a16"), default="a16",
                    help="decoder experts in the decode passes: a16 (default, what the engine serves: P4004 "
                         "moe_dec_a16 on) = W4A16 (bf16 x, no input_scale) as NVIDIA's recipe serves decode rows; a4 = "
                         "NVFP4 W4A4 as labelled (prefill too; gate with G53_PATCHES=-moe_dec_a16); the prefill pass "
                         "stays W4A4 either way. gate.py refuses a dump whose form differs from the engine's")
    args = ap.parse_args()
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    ck = Ckpt(args.weights)
    ref = Ref(ck, dev, args.tp, args.layers, args.mhc_mix, args.experts_decode == "a16")
    tok = None
    if args.ids:
        ids, text = [int(t) for t in args.ids.split(",")], None
    else:
        tok, text, ids = chat_prompt(args.weights, args.prompt_len)
        print("[ref] prompt:", repr(text), flush=True)
    t0 = time.time()
    n0 = len(ids)
    tokens = torch.tensor(ids, device=dev)
    pos = torch.arange(n0, device=dev)
    gen, hs = [], []
    for p in range(args.decode + 1):
        D = {}
        hn, logits = ref.forward(tokens, pos, D, decode=p > 0)
        hs.append(hn)
        nxt = greedy(logits[-1])
        gen.append(nxt)
        save_file(cpu(D), os.path.join(args.out, f"pass{p:02d}.safetensors"))
        print(f"[ref] pass {p} rows {tokens.numel()} → token {nxt}"
              f"{' ' + repr(tok.decode([nxt])) if tok else ''}  ({time.time() - t0:.0f}s)", flush=True)
        tokens = torch.tensor([nxt], device=dev)
        pos = torch.tensor([n0 + p], device=dev)
    drafts = []
    if args.mtp:
        D = {}
        h0 = hs[0]                                                                       # prompt rows' hidden
        nxt_ids = torch.tensor(ids[1:] + [gen[0]], device=dev)
        Dk = {}
        g_, lg, sels = ref.mtp(nxt_ids, torch.arange(n0, device=dev), h0, Dk)
        D.update({f"step0.{k_}": v_ for k_, v_ in Dk.items()})
        drafts.append(greedy(lg[-1]))
        share, gprev = sels[-1], g_[-1:]
        for k in range(1, args.mtp):
            Dk = {}
            g_, lg, _ = ref.mtp(torch.tensor([drafts[-1]], device=dev), torch.tensor([n0 - 1 + k], device=dev),
                                gprev, Dk, share=share)
            D.update({f"step{k}.{k_}": v_ for k_, v_ in Dk.items()})
            drafts.append(greedy(lg[-1]))
            gprev = g_
        D["drafts"] = torch.tensor(drafts)
        D["share_tokens"] = share
        save_file(cpu(D), os.path.join(args.out, "mtp.safetensors"))
    meta = {"prompt": text, "prompt_ids": ids, "generated_ids": gen, "mtp_drafts": drafts, "tp": args.tp,
            "mhc_mix": args.mhc_mix, "experts_decode": args.experts_decode,
            "layers": args.layers, "weights": args.weights, "notes": ref.notes,
            "passes": [f"pass{p:02d}.safetensors" for p in range(args.decode + 1)], "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print("[ref] generated ids:", gen)
    if tok:
        print("[ref] continuation:", repr(tok.decode(gen)))
        if drafts:
            print("[ref] mtp drafts  :", drafts, repr(tok.decode(drafts)), "vs greedy", gen[1:1 + len(drafts)])
    for n in sorted(set(ref.notes)):
        print("[ref] note:", n)
    print(f"[ref] done {time.time() - t0:.0f}s → {args.out}")


if __name__ == "__main__":
    main()
