#!/usr/bin/env python3
"""glm53f_vision_ref.py — torch reference of the GLM-5.3-Flash vision tower (images, video) for the engine's check
(engine/src/model/vision.h has the forward; engine/tests/test_vision.py compares).

Behaviour: zai upstream vLLM @1b9e16f vllm/models/glm5next/common/multimodal.py (Glm5NextVisionTransformer), with the
wrapper's eps (common/model.py _VISION_RMS_NORM_EPS = 1e-6 for the block norms; post_layernorm = vision_config's 1e-5;
q / k norms 1e-5), the rotary cache as upstream builds it (rotary_embedding/base.py: fp32 cos / sin on the GPU, cached
in bf16), fused_qk_norm_rope's math (csrc/fused_qknorm_rope_kernel.cu: fp32 x · (rsqrt · w), NeoX rotation, one
rounding). Formats as the checkpoint labels them (glm53f_load.py's exact dequantizers): attention qkv / proj MXFP8 W8A8
(activation = upstream _mxfp8_e4m3_quantize_torch), MLP + merger W4A16 NVFP4 (exact bf16 weights, × weight_scale_2 on
the fp32 sum), the rest bf16. Linears: fp32 sums of exact products (TF32 off), one bf16 rounding (+ bias in it).

Two forwards on the same weights:
  Tower.forward()  the plain math written out here (what the engine is checked against)
  upstream()       upstream's own module code (ref/upstream-vllm/repo multimodal.py, imported with a stub `vllm`
                   package whose layers apply the formats above and upstream's native op semantics: vllm/ir layernorm,
                   SiluAndMulWithClamp.forward_native) — the check that forward() has upstream's structure (patch and
                   rope order, residual order, downsample view, merger)
CLI (one GPU): python tools/ref/glm53f_vision_ref.py --model DIR [--image W H] — a synthetic image: forward vs
upstream, and forward's fp32 sums vs fp64 sums (the reference's own rounding floor).
"""
import argparse
import json
import math
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from glm53f_load import Ckpt, mxfp8_act, mxfp8_bf16, nvfp4_bf16  # noqa: E402

BF = torch.bfloat16
V = "model.visual."
BLOCK_EPS, POST_EPS, QK_EPS, LN_EPS = 1e-6, 1e-5, 1e-5, 1e-5
LIMIT = 10.0
ROPE_MAX = 8192
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def rope_cache(dev):
    """upstream RotaryEmbedding (head 64, partial 0.5 → rotary dim 32, base 10000): cat(cos, sin) [ROPE_MAX, 32] bf16."""
    inv = 1.0 / (10000 ** (torch.arange(0, 32, 2, dtype=torch.float, device=dev) / 32))
    t = torch.arange(ROPE_MAX, dtype=torch.float, device=dev)
    freqs = torch.einsum("i,j -> ij", t, inv)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(BF)


def rot_pos(grids, dev):
    """upstream rot_pos_emb's pos_ids: (row, column) of each patch, merge-block order, repeated per frame."""
    ids = []
    for t, h, w in grids:
        hp = torch.arange(h).unsqueeze(1).expand(-1, w).reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).flatten()
        wp = torch.arange(w).unsqueeze(0).expand(h, -1).reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).flatten()
        ids.append(torch.stack([hp, wp], dim=-1).repeat(t, 1))
    return torch.cat(ids).to(dev)


def qk_norm_rope(qkv, qw, kw, cs):
    """fused_qk_norm_rope over q and k of each head (16 × 64), cs = cat(cos, sin) [P, 64] bf16 (cos 32 ‖ sin 32)."""
    P = qkv.shape[0]
    out = qkv.clone()
    c, s = cs[:, :32].float().unsqueeze(1), cs[:, 32:].float().unsqueeze(1)
    for part, w in ((0, qw), (1, kw)):
        x = qkv[:, part * 1024:(part + 1) * 1024].float().view(P, 16, 64)
        rs = torch.rsqrt(x.square().mean(-1, keepdim=True) + QK_EPS)
        y = x * (rs * w.float())
        y0, y1 = y[..., :32], y[..., 32:]
        r = torch.cat((y0 * c - y1 * s, y1 * c + y0 * s), dim=-1)
        out[:, part * 1024:(part + 1) * 1024] = r.view(P, 1024).to(BF)
    return out


def attention(qkv, seqs, mm):
    """per sequence, 16 heads × 64: softmax(q kᵀ / 8) v in fp32 (or fp64) → bf16 [P, 1024]."""
    out = torch.empty(qkv.shape[0], 1024, dtype=BF, device=qkv.device)
    s0 = 0
    for L in seqs:
        q, k, v = (qkv[s0:s0 + L, i * 1024:(i + 1) * 1024].to(mm).view(L, 16, 64).transpose(0, 1) for i in range(3))
        for h0 in range(0, 16, 4):
            S = (q[h0:h0 + 4] @ k[h0:h0 + 4].transpose(1, 2)) * 0.125
            o = torch.softmax(S, dim=-1) @ v[h0:h0 + 4]
            out[s0:s0 + L, h0 * 64:(h0 + 4) * 64] = o.transpose(0, 1).reshape(L, 256).to(BF)
        s0 += L
    return out


class Tower:
    """The vision tower's weights (exact dequantized images on `dev`) and the plain-math forward."""

    def __init__(self, model_dir, dev="cuda"):
        ck = Ckpt(model_dir)
        self.cfg = ck.cfg
        self.dev = dev
        g = lambda n: ck.get(V + n, dev)  # noqa: E731
        self.patch_w = g("patch_embed.proj.weight").reshape(1024, -1)
        self.patch_b = g("patch_embed.proj.bias")

        def nv(p, bias=True):
            return dict(w=nvfp4_bf16(g(p + ".weight"), g(p + ".weight_scale").view(torch.uint8), dev),
                        a=g(p + ".weight_scale_2").float(), b=g(p + ".bias") if bias else None)

        def mx(p):
            return dict(w=mxfp8_bf16(g(p + ".weight"), g(p + ".weight_scale")), b=g(p + ".bias"))
        self.blocks = []
        for i in range(24):
            p = f"blocks.{i}."
            self.blocks.append(dict(n1=g(p + "norm1.weight"), n2=g(p + "norm2.weight"), qn=g(p + "attn.q_norm.weight"),
                                    kn=g(p + "attn.k_norm.weight"), qkv=mx(p + "attn.qkv"), proj=mx(p + "attn.proj"),
                                    gate=nv(p + "mlp.gate_proj"), up=nv(p + "mlp.up_proj"),
                                    down=nv(p + "mlp.down_proj")))
        self.post_w = g("post_layernorm.weight")
        self.ds_w, self.ds_b = g("downsample.weight"), g("downsample.bias")
        self.m_proj = nv("merger.proj", False)
        self.ln_w, self.ln_b = g("merger.post_projection_norm.weight"), g("merger.post_projection_norm.bias")
        self.m_gate, self.m_up, self.m_down = (nv(f"merger.{n}_proj", False) for n in ("gate", "up", "down"))
        self.cs = rope_cache(dev)

    # one linear: fp32 (or fp64) sum of exact products, one bf16 rounding
    @staticmethod
    def mm(x, w, mm):
        return (x.to(mm) @ w.to(mm).t()).float()

    def lin_nv(self, x, L, mm):
        v = self.mm(x, L["w"], mm) * L["a"]
        return (v + L["b"].float() if L["b"] is not None else v).to(BF)

    def lin_mx(self, x, L, mm):  # MXFP8 W8A8: bf16(bf16(v) + b) (the MXFP8 GEMM's bf16 out, then the bias add)
        return (self.mm(mxfp8_act(x), L["w"], mm).to(BF).float() + L["b"].float()).to(BF)

    @staticmethod
    def rms(x, w, eps):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(BF)

    @staticmethod
    def swiglu(g, u):  # bf16(bf16(silu(min(g, L))) · clamp(u, ±L))
        gc, uc = g.float().clamp(max=LIMIT), u.float().clamp(-LIMIT, LIMIT)
        return ((gc / (1.0 + torch.exp(-gc))).to(BF).float() * uc).to(BF)

    def forward(self, pixels, grids, mm=torch.float32, taps=None):
        """pixels bf16 [P, 1176] (the processor's normalized bytes), grids [(t, h, w)] → embeddings bf16 [P/4, 4096]."""
        T = taps if taps is not None else {}
        seqs = [h * w for t, h, w in grids for _ in range(t)]
        pos = rot_pos(grids, self.dev)
        cs = torch.cat((self.cs[pos[:, 0], :16], self.cs[pos[:, 1], :16], self.cs[pos[:, 0], 16:],
                        self.cs[pos[:, 1], 16:]), dim=-1)  # [P, 64]: cos(row) cos(col) ‖ sin(row) sin(col)
        r = (self.mm(pixels, self.patch_w, mm) + self.patch_b.float()).to(BF)
        T["embed"] = r
        prev = None
        for i, b in enumerate(self.blocks):
            if prev is not None:
                r = (prev.float() + r.float()).to(BF)
                if i == 1:
                    T["block0"] = r
            n = self.rms(r, b["n1"], BLOCK_EPS)
            qkv = qk_norm_rope(self.lin_mx(n, b["qkv"], mm), b["qn"], b["kn"], cs)
            o = attention(qkv, seqs, mm)
            r = (self.lin_mx(o, b["proj"], mm).float() + r.float()).to(BF)
            n = self.rms(r, b["n2"], BLOCK_EPS)
            h = self.swiglu(self.lin_nv(n, b["gate"], mm), self.lin_nv(n, b["up"], mm))
            prev = self.lin_nv(h, b["down"], mm)
        r = (prev.float() + r.float()).to(BF)
        T["block23"] = r
        n = self.rms(r, self.post_w, POST_EPS)
        T["post"] = n
        x = n.view(-1, 2, 2, 1024).permute(0, 3, 1, 2)
        d = (F.conv2d(x.to(mm), self.ds_w.to(mm)).flatten(1).float() + self.ds_b.float()).to(BF)
        T["merge_in"] = d
        m = self.lin_nv(d, self.m_proj, mm)
        ln = F.layer_norm(m.float(), (4096,), self.ln_w.float(), self.ln_b.float(), LN_EPS).to(BF)
        m = F.gelu(ln.float()).to(BF)
        h = self.swiglu(self.lin_nv(m, self.m_gate, mm), self.lin_nv(m, self.m_up, mm))
        e = self.lin_nv(h, self.m_down, mm)
        T["out"] = e
        return e


# ---- upstream's module code with a stub vllm ------------------------------------------------------------------------

def _stub_vllm(tower):
    """Install a stub `vllm` (+ `einops` if missing) under sys.modules: every name the upstream file imports resolves;
    the layers the vision tower uses are the formats above with upstream's native semantics."""
    class Any_:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return Any_()

        def __getattr__(self, n):
            return Any_()

        def __getitem__(self, k):  # Generic[...] in class bases / annotations
            return Any_()

        def __or__(self, o):  # `X | None` annotations
            return Any_()

        __ror__ = __or__

        def __mro_entries__(self, bases):
            return (object,)

    class Mod(types.ModuleType):
        def __getattr__(self, n):
            if n.startswith("__"):
                raise AttributeError(n)
            return Any_()

    class Finder:
        def find_module(self, name, path=None):
            return self if name == "vllm" or name.startswith("vllm.") else None

        def find_spec(self, name, path=None, target=None):
            import importlib.machinery
            if name == "vllm" or name.startswith("vllm."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            m = sys.modules.get(spec.name) or Mod(spec.name)
            m.__path__ = []
            return m

        def exec_module(self, m):
            pass
    sys.meta_path.insert(0, Finder())

    def mod(name, **attrs):  # a stub module, its parents made and linked (`from vllm import x` reads the attribute)
        m = sys.modules.get(name)
        if not isinstance(m, Mod):
            m = Mod(name)
            m.__path__ = []
            sys.modules[name] = m
            if "." in name:
                parent, leaf = name.rsplit(".", 1)
                setattr(mod(parent), leaf, m)
        m.__dict__.update(attrs)
        return m

    class Lin(torch.nn.Module):  # every vLLM linear: y = fn(x) (bf16), returns (y, None); fn set by the loader
        def __init__(self, *a, **k):
            super().__init__()
            self.fn = None

        def forward(self, x):
            sh = x.shape
            y = self.fn(x.reshape(-1, sh[-1]))
            return y.reshape(*sh[:-1], y.shape[-1]), None

    class RMSNorm(torch.nn.Module):  # vllm/ir/ops/layernorm.py rms_norm / fused_add_rms_norm (native)
        def __init__(self, hidden, eps=1e-6, **k):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden, dtype=BF))
            self.variance_epsilon = eps

        def forward(self, x, residual=None):
            od = x.dtype
            x = x.to(torch.float32)
            if residual is not None:
                x = x + residual.to(torch.float32)
                residual = x.to(od)
            x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            x = (x.to(self.weight.dtype) * self.weight).to(od)
            return x if residual is None else (x, residual)

    class SiluClamp(torch.nn.Module):  # SiluAndMulWithClamp.forward_native
        def __init__(self, swiglu_limit, alpha=1.0, beta=0.0, **k):
            super().__init__()
            self.l, self.al, self.be = float(swiglu_limit), float(alpha), float(beta)

        def forward(self, x):
            d = x.shape[-1] // 2
            g = torch.clamp(x[..., :d], max=self.l)
            u = torch.clamp(x[..., d:], min=-self.l, max=self.l)
            return g * torch.sigmoid(self.al * g) * (u + self.be)

    class Attn(torch.nn.Module):  # MMEncoderAttention: per cu_seqlens sequence, fp32 softmax
        def __init__(self, num_heads, head_size, scale, prefix=""):
            super().__init__()
            self.scale = scale
            self.attn_backend = "TORCH"

        @staticmethod
        def maybe_compute_seq_lens(backend, cu, dev):
            return None

        @staticmethod
        def compute_max_seqlen(backend, cu):
            return int((cu[1:] - cu[:-1]).max())

        @staticmethod
        def maybe_recompute_cu_seqlens(backend, cu, hidden, tp, dev):
            return torch.as_tensor(cu, dtype=torch.int32, device=dev)

        def forward(self, query, key, value, cu_seqlens, max_seqlen=None, sequence_lengths=None):
            out = torch.empty_like(query)
            cu = cu_seqlens.tolist()
            for a, b in zip(cu[:-1], cu[1:]):
                q, k, v = (t[0, a:b].float().transpose(0, 1) for t in (query, key, value))
                p = torch.softmax((q @ k.transpose(1, 2)) * self.scale, dim=-1)
                out[0, a:b] = (p @ v).transpose(0, 1).to(query.dtype)
            return out

    class Rope:  # get_rope(...): cos_sin_cache as rotary_embedding/base.py, bf16
        def __init__(self, head_size, max_position, is_neox_style, rope_parameters, dtype=None):
            rot = int(head_size * rope_parameters.get("partial_rotary_factor", 1.0))
            base = rope_parameters.get("rope_theta", 10000)
            dev = tower.dev
            inv = 1.0 / (base ** (torch.arange(0, rot, 2, dtype=torch.float, device=dev) / rot))
            t = torch.arange(min(max_position, ROPE_MAX), dtype=torch.float, device=dev)
            f = torch.einsum("i,j -> ij", t, inv)
            self.cache = torch.cat((f.cos(), f.sin()), dim=-1).to(BF)

        def get_cos_sin(self, n):
            return self.cache[:n].chunk(2, dim=-1)

    def fused_qk_norm_rope(qkv, nq, nk, nv, hd, eps, qw, kw, cos_sin, is_neox, position_ids):
        cs = cos_sin[position_ids]
        assert is_neox and nq == nk == 16 and hd == 64 and cs.shape[-1] == 64
        qkv.copy_(qk_norm_rope(qkv, qw, kw, cs))

    class Backend:
        FLASHINFER, FLASH_ATTN, TORCH_SDPA = "FLASHINFER", "FLASH_ATTN", "TORCH_SDPA"

    mod("vllm")
    mod("vllm._custom_ops", fused_qk_norm_rope=fused_qk_norm_rope)
    mod("vllm.distributed", get_tensor_model_parallel_world_size=lambda: 1,
        parallel_state=types.SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0),
        utils=types.SimpleNamespace(divide=lambda a, b: a // b))
    mod("vllm.model_executor.layers.activation", SiluAndMulWithClamp=SiluClamp)
    mod("vllm.model_executor.layers.attention", MMEncoderAttention=Attn)
    mod("vllm.model_executor.layers.conv",
        Conv2dLayer=lambda **k: torch.nn.Conv2d(k["in_channels"], k["out_channels"], k["kernel_size"], k["stride"]),
        Conv3dLayer=lambda i, o, kernel_size, stride, bias: torch.nn.Conv3d(i, o, kernel_size, stride, bias=bias))
    mod("vllm.model_executor.layers.fusion.mm_input_norm",
        IdentityInputNorm=type("IdentityInputNorm", (torch.nn.Module,), {"forward": lambda s, x, dt: x.to(dt)}))
    mod("vllm.model_executor.layers.layernorm", RMSNorm=RMSNorm)
    mod("vllm.model_executor.layers.linear", ColumnParallelLinear=Lin, MergedColumnParallelLinear=Lin,
        QKVParallelLinear=Lin, RowParallelLinear=Lin)
    mod("vllm.model_executor.layers.rotary_embedding", get_rope=lambda **k: Rope(**k))
    mod("vllm.model_executor.models.vision", get_vit_attn_backend=lambda **k: Backend.TORCH_SDPA,
        is_vit_use_data_parallel=lambda: False)
    mod("vllm.utils.torch_utils", async_tensor_h2d=lambda t, device: t.to(device))
    mod("vllm.v1.attention.backends.registry", AttentionBackendEnum=Backend)
    try:
        import einops  # noqa: F401
    except ImportError:
        def rearrange(t, pat):
            if pat == "s b ... -> b s ...":
                return t.transpose(0, 1)
            if pat == "b s h d -> s b (h d)":
                b, s, h, d = t.shape
                return t.transpose(0, 1).reshape(s, b, h * d)
            raise NotImplementedError(pat)
        sys.modules["einops"] = types.SimpleNamespace(rearrange=rearrange)


def upstream(tower, pixels, grids):
    """Run upstream's Glm5NextVisionTransformer (ref/upstream-vllm @1b9e16f) on `tower`'s weights."""
    import importlib.util
    _stub_vllm(tower)
    up = os.environ.get("G53_UPSTREAM", os.path.join(ROOT, "ref", "upstream-vllm", "repo"))  # (ref/ stays on the Mac:
    path = os.path.join(up, "vllm", "models", "glm5next", "common", "multimodal.py")         # a copy beside the run)
    spec = importlib.util.spec_from_file_location("glm5next_multimodal_upstream", path)
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    vc = types.SimpleNamespace(**tower.cfg["vision_config"])
    tc = types.SimpleNamespace(**tower.cfg["text_config"])
    m = U.Glm5NextVisionTransformer(tc, vc, norm_eps=BLOCK_EPS, quant_config=None, prefix="visual").to(tower.dev)
    m = m.to(BF)
    m.blocks = m.blocks[:len(tower.blocks)]  # (a tower cut short: the same blocks)
    with torch.no_grad():
        m.patch_embed.proj.weight.copy_(tower.patch_w.view(1024, 3, 2, 14, 14))
        m.patch_embed.proj.bias.copy_(tower.patch_b)
        for blk, b in zip(m.blocks, tower.blocks):
            blk.norm1.weight.copy_(b["n1"]), blk.norm2.weight.copy_(b["n2"])
            blk.attn.q_norm.weight.copy_(b["qn"]), blk.attn.k_norm.weight.copy_(b["kn"])
            blk.attn.qkv.fn = lambda x, L=b["qkv"]: tower.lin_mx(x, L, torch.float32)
            blk.attn.proj.fn = lambda x, L=b["proj"]: tower.lin_mx(x, L, torch.float32)
            blk.mlp.gate_up_proj.fn = lambda x, b=b: torch.cat(
                (tower.lin_nv(x, b["gate"], torch.float32), tower.lin_nv(x, b["up"], torch.float32)), dim=-1)
            blk.mlp.down_proj.fn = lambda x, L=b["down"]: tower.lin_nv(x, L, torch.float32)
        m.post_layernorm.weight.copy_(tower.post_w)
        m.downsample.weight.copy_(tower.ds_w), m.downsample.bias.copy_(tower.ds_b)
        mg = m.merger
        mg.proj.fn = lambda x: tower.lin_nv(x, tower.m_proj, torch.float32)
        mg.post_projection_norm.weight.copy_(tower.ln_w), mg.post_projection_norm.bias.copy_(tower.ln_b)
        mg.gate_up_proj.fn = lambda x: torch.cat(
            (tower.lin_nv(x, tower.m_gate, torch.float32), tower.lin_nv(x, tower.m_up, torch.float32)), dim=-1)
        mg.down_proj.fn = lambda x: tower.lin_nv(x, tower.m_down, torch.float32)
        return m(pixels, [list(g) for g in grids])


def compare(a, b):
    """(max |a − b| / max |b|, mean |a − b| / mean |b|, min row cosine)"""
    a, b = a.float(), b.float()
    d = (a - b).abs()
    cos = F.cosine_similarity(a, b, dim=-1).min().item()
    return d.max().item() / b.abs().max().item(), d.mean().item() / b.abs().mean().item(), cos


def synthetic(w, h, seed=0):
    """A deterministic test picture (gradients, rings, a checker, noise) as HxWx3 uint8."""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    r = ((x / w) * 255)
    gg = (127 + 127 * torch.sin(torch.sqrt((x - w / 2) ** 2 + (y - h / 2) ** 2) / 9))
    b = (((x // 37 + y // 29) % 2) * 200 + torch.rand(h, w, generator=g) * 55)
    return torch.stack((r, gg, b), dim=-1).clamp(0, 255).to(torch.uint8).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="/models/GLM-5.3-Flash-FP4-Local")
    ap.add_argument("--image", type=int, nargs=2, default=(1024, 1024), metavar=("W", "H"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "server"))
    import media
    M = media.Media(a.model)
    patches, grid = media.preprocess_frames([synthetic(*a.image)], False)
    tab = torch.from_numpy(M.norm_table())
    pix = tab[torch.arange(3).repeat_interleave(392).unsqueeze(0), torch.from_numpy(patches).long()].to(BF).cuda()
    t0 = time.time()
    tw = Tower(a.model)
    print(f"[vref] weights {time.time() - t0:.1f} s · image {a.image[0]}×{a.image[1]} → grid {grid} "
          f"({patches.shape[0]} patches, {patches.shape[0] // 4} tokens)")
    with torch.no_grad():
        e32 = tw.forward(pix, [grid])
        e64 = tw.forward(pix, [grid], mm=torch.float64)
        eu = upstream(tw, pix, [grid])
    print("[vref] forward vs upstream module    max %.3e · mean %.3e · min row cos %.6f" % compare(e32, eu))
    print("[vref] fp32 vs fp64 sums (the floor) max %.3e · mean %.3e · min row cos %.6f" % compare(e32, e64))


if __name__ == "__main__":
    main()
