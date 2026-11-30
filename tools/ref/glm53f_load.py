"""GLM-5.3-Flash checkpoint access and exact dequantization for the reference forward (docs/model.md).

Ckpt(dir).get(name) reads one tensor (safetensors, lazy per shard). Dequantizers return bf16 weights that are exact
images of the stored values (MXFP8, NVFP4 block values) or the raw FP8 + scale pair (FP8_PB_WO, run as W8A8).
csf_decode() expands one csf_32x2_v1 NVFP4 scale plane to its logical e4m3 bytes (vectorised; same stream order as
the official decoder, tests/quantization/csf_fixtures.py::decode_planes).
"""
import json
import os

import torch
from safetensors import safe_open

P = "model.language_model."
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class Ckpt:
    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            self.map = json.load(f)["weight_map"]
        self.cfg = json.load(open(os.path.join(root, "config.json")))
        self._h = {}

    def has(self, name):
        return name in self.map

    def get(self, name, device="cpu"):
        shard = self.map[name]
        h = self._h.get(shard)
        if h is None:
            h = self._h[shard] = safe_open(os.path.join(self.root, shard), framework="pt", device="cpu")
        return h.get_tensor(name).to(device)

    def quant(self, module):  # quantization_config entry of one module (None = bf16)
        return self.cfg["quantization_config"]["quantized_layers"].get(module)


# ---- dequantizers ------------------------------------------------------------------------------------------------

def mxfp8_bf16(w8, s_u8):
    """e4m3 [N, K] · 2^(e8m0 − 127) per 32 along K → bf16 (exact)."""
    n, k = w8.shape
    w = w8.float().view(n, k // 32, 32) * torch.exp2(s_u8.float() - 127.0).view(n, k // 32, 1)
    out = w.view(n, k).to(torch.bfloat16)
    return out


def fp4_values(packed_u8, n, k, device):
    lut = torch.tensor(E2M1, dtype=torch.float32, device=device)
    p = packed_u8.to(device)
    lo = (p & 0x0F).long()
    hi = (p >> 4).long()
    return torch.stack((lut[lo], lut[hi]), dim=-1).reshape(n, k)


def nvfp4_bf16(packed_u8, scale_e4m3_bytes, device):
    """e2m1 [N, K] (2 per byte, low nibble first) × e4m3 [N, K/16] → bf16 (exact: ≤ 5 significant bits)."""
    n, k2 = packed_u8.shape
    k = 2 * k2
    v = fp4_values(packed_u8, n, k, device)
    s = scale_e4m3_bytes.to(device).view(torch.float8_e4m3fn).float()
    w = (v.view(n, k // 16, 16) * s.view(n, k // 16, 1)).view(n, k)
    out = w.to(torch.bfloat16)
    assert torch.equal(out.float(), w), "NVFP4 block value not exact in bf16"
    return out


def csf_decode(bases, codes, page_bases, offsets, exceptions, rows, cols):
    """csf_32x2_v1 → logical scale bytes [rows, cols] (uint8 = e4m3 bit patterns)."""
    assert rows % 128 == 0 and cols % 4 == 0, (rows, cols)
    dev = codes.device
    tr, tc = rows // 128, cols // 4
    c = codes.view(torch.uint8).reshape(tr, tc, 2, 4, 32)            # [tile row, col group, col pair, row sub, row]
    nib = torch.stack(((c & 15), (c >> 4)), dim=-1).to(torch.int16)  # [..., 2 cols]
    # logical[tr*128 + rs*32 + i, tc*4 + cp*2 + j] = nib[tr, tc, cp, rs, i, j]
    off = nib.permute(0, 3, 4, 1, 2, 5).reshape(rows, cols)
    val = bases.view(torch.uint8).to(torch.int16).view(rows, 1) + off
    assert int(val.max()) <= 255
    logical = val.to(torch.uint8)
    nblk = tr * tc * 2 * 4
    b = torch.arange(nblk, device=dev)
    group = b // 8                                                    # 8 blocks (2 col pairs × 4 row subs) per group
    page = group // 32
    offs = offsets.view(torch.int16).to(torch.int64) & 0xFFFF
    pbase = page_bases.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    start = offs[b + page]
    stop = offs[b + page + 1]
    origin = pbase[page] // 2
    cnt = stop - start
    exc = exceptions.view(torch.int16).to(torch.int64) & 0xFFFF
    assert int(cnt.sum()) == exc.numel(), (int(cnt.sum()), exc.numel())
    if exc.numel():
        blk = torch.repeat_interleave(b, cnt)
        first = torch.cumsum(cnt, 0) - cnt
        k = torch.arange(exc.numel(), device=dev) - torch.repeat_interleave(first, cnt)
        idx = origin[blk] + start[blk] + k
        rec = exc[idx]
        assert torch.equal(torch.sort(idx).values, torch.arange(exc.numel(), device=dev))
        # block → (tile row, col group, col pair, row sub)
        rs = blk % 4
        cp = (blk // 4) % 2
        g = blk // 8
        t_r, t_c = g // tc, g % tc
        rb, cb = (rec & 255) // 2, (rec & 255) % 2
        r_ = t_r * 128 + rs * 32 + rb
        c_ = t_c * 4 + cp * 2 + cb
        logical[r_, c_] = (rec >> 8).to(torch.uint8)
    return logical


def csf_decode_loop(bases, codes, page_bases, offsets, exceptions, rows, cols):
    """Direct port of the official stream decoder (slow; used once to cross-check csf_decode)."""
    bases = bases.view(torch.uint8).tolist()
    codes = codes.view(torch.uint8).tolist()
    pb = (page_bases.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).tolist()
    of = (offsets.view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
    ex = (exceptions.view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
    logical = [[0] * cols for _ in range(rows)]
    block = group = cursor = 0
    for tr in range(0, rows, 128):
        for tc in range(0, cols, 4):
            for c in range(tc, min(tc + 4, cols), 2):
                for r in range(tr, min(tr + 128, rows), 32):
                    width = min(2, cols - c)
                    size = 32 * width * 4 // 8
                    nib = []
                    for byte in codes[cursor:cursor + size]:
                        nib += [byte & 15, byte >> 4]
                    vals = [[bases[r + i] + nib[i * width + j] for j in range(width)] for i in range(32)]
                    page = group // 32
                    start, stop = of[block + page], of[block + page + 1]
                    origin = pb[page] // 2
                    for rec in ex[origin + start: origin + stop]:
                        row, col = divmod(rec & 255, 2)
                        vals[row][col] = rec >> 8
                    for i in range(32):
                        for j in range(width):
                            logical[r + i][c + j] = vals[i][j]
                    block += 1
                    cursor += size
            group += 1
    return torch.tensor(logical, dtype=torch.uint8)


def expert_scales(ck, prefix, rows, cols, device):
    """NVFP4 block scales of one expert projection: csf planes (layers 3–44) or a plain e4m3 tensor (MTP)."""
    if ck.has(prefix + ".weight_scale"):
        return ck.get(prefix + ".weight_scale", device).view(torch.uint8)
    g = lambda part: ck.get(f"{prefix}.weight_scale.csf32_{part}", device)
    return csf_decode(g("bases"), g("codes"), g("page_bases"), g("offsets"), g("exceptions"), rows, cols)


# ---- linears (fp32 sums of exact products, one bf16 rounding) ------------------------------------------------------

def lin(x, w_bf16):
    """bf16 activation × bf16 (exact) weight, fp32 accumulate → bf16."""
    return (x.float() @ w_bf16.float().t()).to(torch.bfloat16)


def lin_f32(x, w_bf16):
    return x.float() @ w_bf16.float().t()


def mxfp8_act(x):
    """MXFP8 activation (upstream mxfp8_utils.py:61-72): per 32 along K, e = clamp(ceil(log2(max(amax, tiny)/448))+127,
    0, 254), q = e4m3_rn(x / 2^(e−127)). Returns the dequantized values q·2^(e−127) (exact in fp32)."""
    t, k = x.shape
    xb = x.float().view(t, k // 32, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    e = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    sc = torch.exp2(e - 127.0)
    q = (xb / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * sc).view(t, k)


def e2m1_rn(v):
    """Round to the e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even (upstream cast_to_fp4 thresholds)."""
    a = v.abs()
    r = torch.where(a <= 0.25, 0.0, torch.where(a < 0.75, 0.5, torch.where(a <= 1.25, 1.0, torch.where(
        a < 1.75, 1.5, torch.where(a <= 2.5, 2.0, torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)))))))
    return torch.sign(v) * r


def nvfp4_act(x, G):
    """NVFP4 activation with global scale G (fp32 0-d tensor; upstream nvfp4_emulation_utils.py:791-806, kernel
    nvfp4_utils.cuh:263-297): s = e4m3(min(G·amax/6, 448)), q = e2m1(clamp(x·G/s, ±6)). Returns q·s (exact in bf16;
    the true value is q·s/G — the 1/G goes into the GEMM alpha)."""
    t, k = x.shape
    xb = x.float().view(t, k // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    s = (G * (amax * (1.0 / 6.0))).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    os_ = torch.where(s != 0, 1.0 / (s * (1.0 / G)), torch.zeros_like(s))
    q = e2m1_rn((xb * os_).clamp(-6.0, 6.0))
    return (q * s).view(t, k)


def act_quant_fp8_128(x):
    """Per token, per 128-wide K group: s = max(amax, 1e-10)/448 (fp32), q = e4m3_rn(clamp(x/s, ±448))."""
    t, k = x.shape
    xg = x.float().view(t, k // 128, 128)
    amax = xg.abs().amax(-1).clamp(min=1e-10)
    s = amax / 448.0
    q = (xg / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, s


def lin_fp8_block(x, w8, s_w):
    """FP8_PB_WO W8A8: y = Σ_g (Σ_{k∈g} q·W8) · s_x[g] · s_w[n/128, g], fp32, → bf16."""
    t, k = x.shape
    n = w8.shape[0]
    g = k // 128
    q, s_x = act_quant_fp8_128(x)                                     # [t, g, 128], [t, g]
    wq = w8.float().view(n, g, 128)
    part = torch.einsum("tgk,ngk->tgn", q.float(), wq)                # exact products, fp32 sums per group
    sw = s_w.float().reshape(-1, g)                                   # [ceil(n/128), g]
    sw_full = sw.repeat_interleave(128, dim=0)[:n]                    # [n, g]
    y = (part * s_x.unsqueeze(-1) * sw_full.t().unsqueeze(0)).sum(1)  # fp32, group order
    return y.to(torch.bfloat16)
