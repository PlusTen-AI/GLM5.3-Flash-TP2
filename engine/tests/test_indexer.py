#!/usr/bin/env python3
"""test_indexer.py — the indexer family (kernels/indexer: head weights, query rotation, LayerNorm + pooling + ring,
scores, local selection, rank merge + expand) on random data (no checkpoint needed).
  python3 engine/tests/test_indexer.py            # the three checks
  python3 engine/tests/test_indexer.py --time     # ms vs floor at 128K and 1M, one run: before (P2108–P2111) →
                                                  # + P2112 P2113 at decode M 1 · verify 3 · c=4 12 (4 × 3) ·
                                                  # mid 64 (4 × 16) · prefill 4096
Checks (one each):
  1. exactness: pooled keys (bytes + scales) and the query's e4m3 rows / scales / scaled head weights bit for bit
     against upstream's Triton kernels (copied below from vllm main @1b9e16f glm5next/nvidia/ops/kpool_compress.py,
     Apache-2.0) and its head-weight scaling (common/attention.py); scores vs exact e4m3 dots
     in the fixed head tree (bitwise count, max rel err); the token lists == torch's top-512 of the engine's scores
     by (higher score, lower pool) + the tail, on one rank and on the 2-rank split + merge, dense and sampled paths,
     with an all-tie row; with this family's patches (P2108 score, P2109 / P2112 decode select, P2110 sample once, P2111
     merge, P2113 prefill select; their long-context / row-count gates opened) on and off — scores bitwise P2108 ==
     base, every list == the reference in both states, P2109 + P2112 also with a small member cap (its refinement and
     tie branches).
  2. batch invariance: a mixed decode batch (2 sequences, verify blocks) vs every row alone: lists bitwise
     (with the patches: P2109 + P2112's path).
  3. prefill chunk split: one chunk vs two (split mid-pool, on the 2-rank cache): pooled cache + ring bitwise, the
     second chunk's lists == the same rows of the one-chunk run.
--stack (unit.sqb; only this): P2122 idx_hist_cpa — P2112's score pass without bulk copies (its pages by cp.async pieces) — vs the
  bulk-copy base, one run: decode-kind idx_select on rank 0 of 2 at 128K and 1M (the long-context path, from 12288
  local pools ≈ 98K tokens; below it neither form runs), rows 1 / 6 / 16 of one sequence and 4 × 3 / 4 × 6 (the c = 4
  row counts); the whole workspace (every local pool's order key, the rows' prefix counts) and the lists bitwise,
  and the call's ms off / on in 5 alternating blocks of 31 calls a state (L2 flushed before each call; a block's
  value = its mean without the 3 lowest and 3 highest): the median block and the blocks' range of each state —
  the off range is the base's spread in this run.
  --build: compile the binding only (no GPU work)."""
import argparse
import functools
import os
import statistics
import sys

import torch
import triton
import triton.language as tl

print = functools.partial(print, flush=True)  # noqa: A001
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--time", action="store_true")
ap.add_argument("--ctx", default="128,1024", help="timing contexts, K tokens")
ap.add_argument("--ws-mb", type=int, default=1024, help="timing: idx_select workspace MiB")
ap.add_argument("--stack", action="store_true", help="unit.sqb only: P2122 idx_hist_cpa vs the bulk-copy base")
ap.add_argument("--build", action="store_true", help="compile the binding only (no GPU work)")
a = ap.parse_args()
m = ext.load("indexer", ["src/kernels/indexer/indexer.cu", "src/model/patches.cc"], log=os.environ.get("G53_BUILD_LOG"))
if a.build:
    print(f"[indexer] built {m.__name__}")
    sys.exit(0)
dev = "cuda"
torch.manual_seed(0)
FAIL = []
TOP, LD, PAGE = 512, 2056, 8448
PERM = torch.tensor(m.perm(), device=dev)  # byte position of each dim: natural = mma[..., PERM]


MINE = ("idx_score_sq", "idx_dec_sel", "idx_sample_once", "idx_merge2", "idx_dec_hist", "idx_pf_hist")  # P2108–P2113


def patches(on):
    for n in MINE:
        m.set_patch(n, on)


def same(name, x, y):
    eq = torch.equal(x, y)
    if not eq:
        FAIL.append(name)
        bad = (x != y).nonzero()
        print(f"  FAIL {name}: {int((x != y).sum())} differ, first {bad[:4].tolist()}")
    else:
        print(f"  ok   {name}")
    return eq


# ---- upstream Triton kernels (vllm main @1b9e16f glm5next/nvidia/ops/kpool_compress.py, verbatim) ---------------------
@triton.jit
def pack_ue8m0_x4(scale):  # stub: only in the MX_SCALE (SM100) branch, never compiled here
    return scale.to(tl.int32)


@triton.jit
def _hadamard128_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x3 = tl.reshape(x, (GROUPS, 2, STRIDE))
    x3 = tl.trans(x3, 0, 2, 1)
    a, b = tl.split(x3)
    x3 = tl.join(a + b, a - b)
    x3 = tl.trans(x3, 0, 2, 1)
    return tl.reshape(x3, (128,))


@triton.jit
def _hadamard128(x):
    x = _hadamard128_stage(x, 64, 1)
    x = _hadamard128_stage(x, 32, 2)
    x = _hadamard128_stage(x, 16, 4)
    x = _hadamard128_stage(x, 8, 8)
    x = _hadamard128_stage(x, 4, 16)
    x = _hadamard128_stage(x, 2, 32)
    x = _hadamard128_stage(x, 1, 64)
    return x * 0.08838834764831845  # 1/sqrt(128)


@triton.jit
def _fwht_stage(x, N: tl.constexpr, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x3 = tl.reshape(x, (GROUPS, 2, STRIDE))
    x3 = tl.trans(x3, 0, 2, 1)
    a, b = tl.split(x3)
    x3 = tl.join(a + b, a - b)
    x3 = tl.trans(x3, 0, 2, 1)
    return tl.reshape(x3, (N,))


@triton.jit
def _fwht_quant_kernel(q_ptr, qout_ptr, sout_ptr, n_rows, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < n_rows
    offs = tl.arange(0, 128)
    x = tl.load(q_ptr + rows[:, None] * 128 + offs[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    N: tl.constexpr = BLOCK_R * 128
    x = tl.reshape(x, (N,))
    x = _fwht_stage(x, N, BLOCK_R * 64, 1)
    x = _fwht_stage(x, N, BLOCK_R * 32, 2)
    x = _fwht_stage(x, N, BLOCK_R * 16, 4)
    x = _fwht_stage(x, N, BLOCK_R * 8, 8)
    x = _fwht_stage(x, N, BLOCK_R * 4, 16)
    x = _fwht_stage(x, N, BLOCK_R * 2, 32)
    x = _fwht_stage(x, N, BLOCK_R, 64)
    x = x * 0.08838834764831845  # 1/sqrt(128), exact in fp32
    x = x.to(tl.bfloat16).to(tl.float32)
    x = tl.reshape(x, (BLOCK_R, 128))
    absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(absmax * (1.0 / 448.0))))
    y = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0)
    tl.store(qout_ptr + rows[:, None] * 128 + offs[None, :], y, mask=rmask[:, None])
    tl.store(sout_ptr + rows, scale, mask=rmask)


@triton.jit
def _kpool_softmax_rotate_write_cache_kernel(
    buf_fp8_ptr, buf_fp32_ptr, slot_k_ptr, slot_score_ptr, ape_ptr, loc_ptr, write_mask_ptr, compressed_k_ptr,
    compressed_scale_ptr, slot_k_stride_0, slot_k_stride_1, slot_score_stride_0, slot_score_stride_1, ape_stride_0,
    PAGE_SIZE: tl.constexpr, BUF_NUMEL_PER_PAGE: tl.constexpr, POOL_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr, ROUND_SCALE: tl.constexpr, MX_SCALE: tl.constexpr,
    HAS_WRITE_MASK: tl.constexpr, RETURN_COMPRESSED: tl.constexpr, WRITE_CACHE: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    do_write = True
    if HAS_WRITE_MASK:
        do_write = tl.load(write_mask_ptr + row)
    offs = tl.arange(0, BLOCK_D)
    mask = (offs < HEAD_DIM) & do_write
    max_score = tl.full((BLOCK_D,), -float("inf"), tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        score = tl.load(slot_score_ptr + row * slot_score_stride_0 + slot * slot_score_stride_1 + offs, mask=mask,
                        other=0.0).to(tl.float32)
        score += tl.load(ape_ptr + slot * ape_stride_0 + offs, mask=mask, other=0.0).to(tl.float32)
        max_score = tl.maximum(max_score, score)
    acc = tl.full((BLOCK_D,), 0.0, tl.float32)
    denom = tl.full((BLOCK_D,), 0.0, tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        score = tl.load(slot_score_ptr + row * slot_score_stride_0 + slot * slot_score_stride_1 + offs, mask=mask,
                        other=0.0).to(tl.float32)
        score += tl.load(ape_ptr + slot * ape_stride_0 + offs, mask=mask, other=0.0).to(tl.float32)
        prob = tl.exp(score - max_score)
        denom += prob
        k = tl.load(slot_k_ptr + row * slot_k_stride_0 + slot * slot_k_stride_1 + offs, mask=mask,
                    other=0.0).to(tl.float32)
        acc += k * prob
    x = acc / denom
    x = tl.where(do_write, x, 0.0).to(tl.bfloat16).to(tl.float32)
    x = _hadamard128(x).to(tl.bfloat16).to(tl.float32)
    fp8_max = 448.0
    fp8_max_inv = 1.0 / fp8_max
    absmax = tl.max(tl.abs(x), axis=0)
    absmax = tl.maximum(absmax, 1e-4)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(absmax * fp8_max_inv)))
    else:
        scale = absmax * fp8_max_inv
    quantized = x / scale
    quantized = tl.minimum(tl.maximum(quantized, -fp8_max), fp8_max)
    if WRITE_CACHE:
        loc = tl.load(loc_ptr + row, mask=do_write, other=0)
        loc_page_index = loc // PAGE_SIZE
        loc_token_offset_in_page = loc % PAGE_SIZE
        out_k_offsets = loc_page_index * BUF_NUMEL_PER_PAGE + loc_token_offset_in_page * HEAD_DIM + offs
        out_s_offset = (loc_page_index * BUF_NUMEL_PER_PAGE // 4 + S_OFFSET_NBYTES_IN_PAGE // 4
                        + loc_token_offset_in_page)
        tl.store(buf_fp8_ptr + out_k_offsets, quantized, mask=mask)
        if MX_SCALE:
            tl.store(buf_fp32_ptr.to(tl.pointer_type(tl.int32)) + out_s_offset, pack_ue8m0_x4(scale), mask=do_write)
        else:
            tl.store(buf_fp32_ptr + out_s_offset, scale, mask=do_write)
    if RETURN_COMPRESSED:
        tl.store(compressed_k_ptr + row * HEAD_DIM + offs, quantized, mask=offs < HEAD_DIM)
        tl.store(compressed_scale_ptr + row, scale)


def tri_query(q, w):  # q [M,32,128] bf16, w [M,32] fp32 → q8 [M,32,128] u8 natural, scale, wq (as the Indexer)
    n = q.shape[0] * 32
    q8 = torch.empty(n, 128, dtype=torch.float8_e4m3fn, device=dev)
    sc = torch.empty(n, 1, dtype=torch.float32, device=dev)
    _fwht_quant_kernel[(triton.cdiv(n, 32),)](q.reshape(n, 128), q8, sc, n, BLOCK_R=32, num_warps=2)
    # common/attention.py _fused_indexer_weight_scale: (w · q_scale) · softmax_scale · n_head^-½
    wq = (w.unsqueeze(-1) * sc.view(-1, 32, 1) * (128 ** -0.5 * 32 ** -0.5)).squeeze(-1)
    return q8.view(torch.uint8).view(-1, 32, 128), sc.view(-1, 32), wq


def tri_pool(kn, gate, ape):  # kn, gate [4G,128] bf16 → cache [pages, 8448] u8 (natural byte order)
    G = kn.shape[0] // 4
    cache = torch.zeros(triton.cdiv(G, 64), PAGE, dtype=torch.uint8, device=dev)
    loc = torch.arange(G, dtype=torch.int64, device=dev)
    sk, ss = kn.view(G, 4, 128), gate.view(G, 4, 128)
    _kpool_softmax_rotate_write_cache_kernel[(G,)](
        cache.view(torch.float8_e4m3fn), cache.view(torch.float32), sk, ss, ape, loc, loc, loc, loc,
        sk.stride(0), sk.stride(1), ss.stride(0), ss.stride(1), ape.stride(0), PAGE_SIZE=64, BUF_NUMEL_PER_PAGE=PAGE,
        POOL_SIZE=4, HEAD_DIM=128, S_OFFSET_NBYTES_IN_PAGE=64 * 128, ROUND_SCALE=True, MX_SCALE=False,
        HAS_WRITE_MASK=False, RETURN_COMPRESSED=False, WRITE_CACHE=True, BLOCK_D=128, num_warps=4)
    return cache


# ---- helpers ----------------------------------------------------------------------------------------------------------
def local_count(U, rank, nrank):
    P, rem = U >> 6, U & 63
    return 64 * ((P - rank + nrank - 1) // nrank if P > rank else 0) + (rem if P % nrank == rank else 0)


def new_cache(nrank, rank, slots, pools):
    pages = (local_count(pools, rank, nrank) + 63) // 64 + 1
    return (torch.zeros(slots, pages, PAGE, dtype=torch.uint8, device=dev),
            torch.zeros(slots, 16, 2, 128, dtype=torch.bfloat16, device=dev))


def global_pools(caches, slot, U):
    """pool records [U, 132] (natural byte order: 128 key bytes, 4 scale bytes) from the rank caches"""
    nrank = len(caches)
    g = torch.arange(U, device=dev)
    rank, lg = (g >> 6) % nrank, (((g >> 6) // nrank) << 6) | (g & 63)
    out = torch.empty(U, 132, dtype=torch.uint8, device=dev)
    for r, (pl, _) in enumerate(caches):
        sel = rank == r
        rec = pl[slot].view(-1, PAGE)
        keys = rec[:, :8192].reshape(-1, 128)[:, PERM]  # local pool → natural dims
        scl = rec[:, 8192:].reshape(-1, 4)
        out[sel, :128] = keys[lg[sel]]
        out[sel, 128:] = scl[lg[sel]]
    return out


def seqs_t(rows):  # [(slot, pos0, row0, n)]
    return torch.tensor(rows, dtype=torch.int32, device=dev).view(-1, 4)


def okey(L):
    f = torch.where(L == 0, torch.zeros_like(L), L)
    u = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(u >= 0x80000000, (~u) & 0xFFFFFFFF, u | 0x80000000)


def ref_list(Lrow, p):
    """token list [LD] and count of a row at position p from its scores at global pool index (torch top-k)"""
    U = (p + 1) // 4
    out = torch.full((LD,), -1, dtype=torch.int32, device=dev)
    if U <= TOP:
        out[: p + 1] = torch.arange(p + 1, device=dev, dtype=torch.int32)
        return out, p + 1
    g = torch.arange(U, device=dev, dtype=torch.int64)
    k64 = (okey(Lrow[:U]) << 32) | ((~g) & 0xFFFFFFFF)
    k64 = k64 ^ torch.iinfo(torch.int64).min  # unsigned order in int64
    sel = torch.sort(g[torch.topk(k64, TOP).indices]).values
    tok = (4 * sel[:, None] + torch.arange(4, device=dev)).reshape(-1)
    tail = torch.arange(4 * U, p + 1, device=dev)
    allt = torch.cat([tok, tail]).to(torch.int32)
    out[: allt.numel()] = allt
    return out, allt.numel()


def run_lists(caches, q8, wq, seqs, max_pos, prefill, ws):
    cands = [m.select(q8, wq, seqs, max_pos, prefill, pl, rg, r, len(caches), ws) for r, (pl, rg) in enumerate(caches)]
    return m.merge(torch.stack(cands).contiguous(), seqs)


def rand_w():
    return [(torch.randn(32, 4096, device=dev) * 0.02).bfloat16(), (1 + 0.1 * torch.randn(128, device=dev)).bfloat16(),
            (0.1 * torch.randn(128, device=dev)).bfloat16(), (0.5 * torch.randn(4, 128, device=dev)).bfloat16()]


def e4m3f(b):
    return b.view(torch.float8_e4m3fn).to(torch.float32)


# ---- checks -------------------------------------------------------------------------------------------------------------
def checks():
    m.test_gates(0, 0)  # P2108 / P2109 / P2111 at any length / row count (their defaults gate them on long context)
    W = rand_w()
    T, T2, split = 24000, 9000, 13001  # sequence A (slot 0), sequence C (slot 1); A's 2-chunk split (mid-pool)
    kraw = [torch.randn(T, 128, device=dev).bfloat16(), torch.randn(T2, 128, device=dev).bfloat16()]
    gate = [(2 * torch.randn(T, 128, device=dev)).bfloat16(), (2 * torch.randn(T2, 128, device=dev)).bfloat16()]
    one = [new_cache(1, 0, 2, T // 4)]
    two = [new_cache(2, r, 2, T // 4) for r in (0, 1)]
    two1 = [new_cache(2, r, 2, T // 4) for r in (0, 1)]  # A in one chunk on the split cache (check 3)
    for s, n in ((0, T), (1, T2)):
        m.kpool(kraw[s], gate[s], seqs_t([s, 0, 0, n]), W, one[0][0], one[0][1], 0, 1)
        for r in (0, 1):
            m.kpool(kraw[s], gate[s], seqs_t([s, 0, 0, n]), W, two1[r][0], two1[r][1], r, 2)
            if s == 1:
                m.kpool(kraw[s], gate[s], seqs_t([s, 0, 0, n]), W, two[r][0], two[r][1], r, 2)
    for r in (0, 1):  # A in two chunks: [0, split), [split, T)
        m.kpool(kraw[0][:split].contiguous(), gate[0][:split].contiguous(), seqs_t([0, 0, 0, split]), W, two[r][0],
                two[r][1], r, 2)
        m.kpool(kraw[0][split:].contiguous(), gate[0][split:].contiguous(), seqs_t([0, split, 0, T - split]), W,
                two[r][0], two[r][1], r, 2)
    torch.cuda.synchronize()

    print("[1] exactness vs upstream kernels and torch")
    kn = m.knorm(kraw[0], W)
    ref = tri_pool(kn, gate[0], W[3])
    U = T // 4
    refrec = torch.cat([ref[:, :8192].reshape(-1, 128)[:U], ref[:, 8192:].reshape(-1, 4)[:U]], 1)
    same("pooled keys + scales (1 rank) == upstream Triton", global_pools(one, 0, U), refrec)
    same("pooled keys + scales (2-rank split, 2 chunks) == upstream Triton", global_pools(two, 0, U), refrec)

    # rows: decode / verify / prefill positions of A and C (scores need U > 512: positions ≥ 2051)
    pos = [T - 1, T - 2, T - 3, T - 4, 5000, 2051, 2047, 12000]
    M = len(pos)
    x = torch.randn(M, 4096, device=dev).bfloat16()
    q = torch.randn(M, 32, 128, device=dev).bfloat16()
    q[3] = 0  # all-tie row: every score 0 → the lowest 512 pools
    hw = m.weights(x, W)
    q8, wq = m.query(q, hw)
    tq8, tsc, twq = tri_query(q, hw)
    same("query e4m3 rows == upstream Triton", q8[:, :, PERM], tq8)
    same("scaled head weights == upstream Triton", wq, twq)

    # scores: one rank (global index = local), rows of A one at a time (each its own seq entry)
    seqs = seqs_t(sum(([0, p, i, 1] for i, p in enumerate(pos)), []))
    patches(False)
    Lb = m.score(q8, wq, seqs, 0, M, max(pos), one[0][0], one[0][1], 0, 1)
    Mr = 72  # one sequence's last 72 positions (P2108: five tiles of ≤ 16 rows, several rounds a CTA)
    q8r, wqr = m.query(torch.randn(Mr, 32, 128, device=dev).bfloat16(), torch.randn(Mr, 32, device=dev))
    seqr = seqs_t([0, T - Mr, 0, Mr])
    Lbr = m.score(q8r, wqr, seqr, 0, Mr, T - 1, one[0][0], one[0][1], 0, 1)
    patches(True)
    L = m.score(q8, wq, seqs, 0, M, max(pos), one[0][0], one[0][1], 0, 1)
    Lr = m.score(q8r, wqr, seqr, 0, Mr, T - 1, one[0][0], one[0][1], 0, 1)
    for i, p in enumerate(pos):  # entries ≥ a row's local count are unset (NaN)
        n = local_count((p + 1) // 4, 0, 1) if (p + 1) // 4 > TOP else 0
        L[i, n:] = Lb[i, n:] = 0
    for i in range(Mr):
        n = (T - Mr + i + 1) // 4
        Lr[i, n:] = Lbr[i, n:] = 0
    same("scores P2108 == base, 8 rows of 8 sequences, bitwise", L, Lb)
    same("scores P2108 == base, 72 rows of one sequence, bitwise", Lr, Lbr)
    recs = global_pools(one, 0, U)
    k8, ks = e4m3f(recs[:, :128].contiguous()), recs[:, 128:].contiguous().view(torch.float32)[:, 0]
    qf = e4m3f(q8[:, :, PERM].contiguous())
    nb, nt, worst = 0, 0, 0.0
    for i, p in enumerate(pos):
        Ui = (p + 1) // 4
        if Ui <= TOP:
            continue
        d = torch.einsum("hd,gd->hg", qf[i].double(), k8[:Ui].double())  # exact
        dst = d.view(32, Ui).float()  # one rounding of the exact dot
        e = (wq[i][:, None] * dst.clamp_min(0))  # w_h · relu(d_h), fp32
        ee = e.view(2, 2, 8, Ui)  # [half][pair (h, h+8)][head in 8][pool] → e(h) = w_h r_h + w_{h+8} r_{h+8}
        pair = ee[:, 0] + ee[:, 1]  # [half][8][pool]
        P = pair[:, 0::2] + pair[:, 1::2]  # P_t = e(2t) + e(2t+1)
        Th = (P[:, 0] + P[:, 1]) + (P[:, 2] + P[:, 3])
        Lr = (Th[0] + Th[1]) * ks[:Ui]
        Lk = L[i, :Ui]
        A = (wq[i].abs()[:, None] * dst.clamp_min(0)).sum(0) * ks[:Ui]  # Σ |terms|: the sum's condition
        nb += int((Lk == Lr).sum())
        nt += Ui
        worst = max(worst, float(((Lk - Lr).abs() / A.clamp_min(1e-30)).max()))
    if worst > 1e-4:
        FAIL.append("scores")
    print(f"  {'FAIL' if worst > 1e-4 else 'ok  '} scores vs exact e4m3 dots in the head tree: max err / Σ|terms| "
          f"{worst:.2e} (≤ 1e-4: fp32 order only)")

    # selection: torch top-512 of the engine's scores; 1 rank, 2-rank split + merge; dense and sampled
    tref = [ref_list(L[i], p) for i, p in enumerate(pos)]
    ridx = torch.stack([t[0] for t in tref])
    rcnt = torch.tensor([t[1] for t in tref], dtype=torch.int32, device=dev)
    ws = torch.zeros(m.ws_bytes(M, max(pos), 1, True) * 2 + (64 << 20), dtype=torch.uint8, device=dev)
    for on in (False, True):
        patches(on)
        tag = "patches" if on else "base"
        for path, name in ((0, "dense"), (1, "sampled st 4")):
            m.force_path(path, 4)
            for cs, nm in ((one, "1 rank"), (two, "2-rank split + merge")):
                idx, cnt = run_lists(cs, q8, wq, seqs, max(pos), True, ws)
                same(f"{tag}: lists {nm}, prefill {name} == torch top-512 + tail", idx, ridx)
                same(f"{tag}: counts {nm}, prefill {name}", cnt, rcnt)
        m.force_path(-1, 0)
        for cap in ((0, 16) if on else (0,)):  # decode kind (P2109 when on; cap 16: refinement + tie branches)
            m.dsel_cap(cap)
            for cs, nm in ((one, "1 rank"), (two, "2-rank split + merge")):
                idx, cnt = run_lists(cs, q8, wq, seqs, max(pos), False, ws)
                same(f"{tag}: lists {nm}, decode kind{f' cap {cap}' if cap else ''} == torch top-512 + tail", idx, ridx)
                same(f"{tag}: counts {nm}, decode kind{f' cap {cap}' if cap else ''}", cnt, rcnt)
        m.dsel_cap(0)
    patches(True)

    print("[2] batch invariance: a mixed decode batch vs every row alone")
    # verify block of 5 rows of A at T-5 … T-1, 3 rows of C at T2-3 … T2-1, one decode row of A at 7000 (slot 0)
    rows = [(0, T - 5 + i) for i in range(5)] + [(1, T2 - 3 + i) for i in range(3)] + [(0, 7000)]
    Mb = len(rows)
    qb = torch.randn(Mb, 32, 128, device=dev).bfloat16()
    q8b, wqb = m.query(qb, m.weights(torch.randn(Mb, 4096, device=dev).bfloat16(), W))
    sb = seqs_t([0, T - 5, 0, 5, 1, T2 - 3, 5, 3, 0, 7000, 8, 1])
    wsb = torch.zeros(m.ws_bytes(Mb, T, 2, False), dtype=torch.uint8, device=dev)
    ib, cb = run_lists(two1, q8b, wqb, sb, T - 1, False, wsb)
    alone = []
    for i, (s, p) in enumerate(rows):
        ia, ca = run_lists(two1, q8b[i:i + 1].contiguous(), wqb[i:i + 1].contiguous(), seqs_t([s, p, 0, 1]), p, False,
                           wsb)
        alone.append((ia, ca))
    xh = torch.randn(100, 4096, device=dev).bfloat16()
    same("head weights M 100 (prefill tile) == M 8 (decode kernel)", m.weights(xh, W)[:8], m.weights(xh[:8].contiguous(), W))
    same("lists batched == alone", ib, torch.cat([x[0] for x in alone]))
    same("counts batched == alone", cb, torch.cat([x[1] for x in alone]))

    print("[3] prefill chunk split")
    for r in (0, 1):
        same(f"rank {r} pooled cache, 2 chunks == 1 chunk", two[r][0][0], two1[r][0][0])
        same(f"rank {r} ring, 2 chunks == 1 chunk", two[r][1][0], two1[r][1][0])
    n2 = T - split
    qc = torch.randn(n2, 32, 128, device=dev).bfloat16()
    q8c, wqc = m.query(qc, m.weights(torch.randn(n2, 4096, device=dev).bfloat16(), W))
    wsc = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    i1, c1 = run_lists(two1, q8c, wqc, seqs_t([0, split, 0, n2]), T - 1, True, wsc)  # all rows in one call
    h = n2 // 2  # the chunk's rows in two calls (as two smaller chunks would)
    ia, ca = run_lists(two1, q8c[:h].contiguous(), wqc[:h].contiguous(), seqs_t([0, split, 0, h]), split + h - 1, True,
                       wsc)
    ib2, cb2 = run_lists(two1, q8c[h:].contiguous(), wqc[h:].contiguous(), seqs_t([0, split + h, 0, n2 - h]), T - 1,
                         True, wsc)
    same("chunk lists, one call == two calls", i1, torch.cat([ia, ib2]))
    same("chunk counts, one call == two calls", c1, torch.cat([ca, cb2]))


# ---- timing ---------------------------------------------------------------------------------------------------------------
BW, TF = 273e9, 204e12  # LPDDR5X peak; e4m3 mma.sync peak (HY4's measurement on GB10)


def timed(fn, n=5):
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    fn()
    ts = []
    for _ in range(n):
        flush.zero_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def rand_cache(slots, pools, rank, nrank):
    pl, rg = new_cache(nrank, rank, slots, pools)
    keys = (torch.randn(slots, pl.shape[1], 8192, device=dev) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
    pl[:, :, :8192] = keys.view(torch.uint8)
    sc = torch.exp2(torch.randint(-10, -4, (slots, pl.shape[1], 64), device=dev).float())
    pl[:, :, 8192:] = sc.view(torch.uint8).view(slots, pl.shape[1], 256)
    return pl, rg


NEW = ("idx_dec_hist", "idx_pf_hist")  # this batch (P2112–P2113)
STATES = {"before": (), "new": NEW}  # P2108–P2111 on in both


def state(name):
    patches(True)
    for n in NEW:
        m.set_patch(n, n in STATES[name])


def timing():
    W = rand_w()
    ws = torch.zeros(a.ws_mb << 20, dtype=torch.uint8, device=dev)
    print("[time] per rank (rank 0 of 2), ms (median of 5, L2 flushed) vs floor = max(bytes / 273 GB/s, FLOPs / 204 TFLOPS);"
          " select: before (P2108–P2111) → +P2112 +P2113")
    cases = [("decode M 1", 1, 1, False), ("verify M 3", 1, 3, False), ("c=4 M 12 (4 seq × 3)", 4, 3, False),
             ("mid M 64 (4 seq × 16)", 4, 16, False), ("prefill 4096", 1, 4096, True)]
    for ck in (int(c) for c in a.ctx.split(",")):
        C = ck * 1024
        U = C // 4
        nloc = local_count(U, 0, 2)
        for name, nseq, n, pf in cases:
            caches = [rand_cache(nseq, U, r, 2) for r in (0, 1)]
            M = nseq * n
            rows = sum(([s, C - n, s * n, n] for s in range(nseq)), [])
            seqs = seqs_t(rows)
            q8, wq = m.query(torch.randn(M, 32, 128, device=dev).bfloat16(),
                             m.weights(torch.randn(M, 4096, device=dev).bfloat16(), W))
            need = m.ws_bytes(M, C - 1, 2, pf)
            passes = -(-need // ws.numel())
            pl, rg = caches[0]
            sel = lambda: m.select(q8, wq, seqs, C - 1, pf, pl, rg, 0, 2, ws)  # noqa: E731
            t = {}
            for st in STATES:
                state(st)
                t[st] = timed(sel)
            state("new")
            c1 = m.select(q8, wq, seqs, C - 1, pf, caches[1][0], caches[1][1], 1, 2, ws)
            c0 = sel()
            cs = torch.stack([c0, c1]).contiguous()
            tm = timed(lambda: m.merge(cs, seqs))
            # floor: this rank's keys of every sequence (+ q8, wq), the rows' MMA work (pools each row sees)
            pools_row = [local_count((C - n + i + 1) // 4, 0, 2) for i in range(n)]
            flops = nseq * sum(pools_row) * 32 * 128 * 2
            byts = nseq * nloc * 132 + M * (4096 + 128)
            fl = max(byts / BW, flops / TF) * 1e3
            print(f"  {ck:5d}K {name:22s}: select {t['before']:7.3f} → {t['new']:7.3f} + merge "
                  f"{tm:.3f} ms · floor {fl:7.3f} ({'mem' if byts / BW >= flops / TF else 'mma'}; {byts / 1e6:.1f} MB, "
                  f"{flops / 1e9:.1f} GFLOP) · ratio {(t['before'] + tm) / fl:.2f} → {(t['new'] + tm) / fl:.2f}"
                  + (f" · {passes} passes" if passes > 1 else ""))
            del caches, cs, c0, c1
            torch.cuda.empty_cache()


# ---- unit.sqb: P2122 idx_hist_cpa (the score pass without bulk copies) ------------------------------------------------
def stack():
    W = rand_w()
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)

    def block(fn, n=31, cut=3):
        fn()
        ts = []
        for _ in range(n):
            flush.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        return statistics.fmean(ts[cut:-cut])

    patches(True)
    print("[stack] P2122 idx_hist_cpa (k_sqb: pages by cp.async pieces) vs the bulk-copy base — decode-kind idx_select, "
          "rank 0 of 2, P2108 / P2109 / P2112 on. bitwise: the workspace (order keys of every local pool, prefix "
          "counts) and the list. ms of the call (k_hzero + k_sqb + k_dsel; L2 flushed): 5 alternating blocks of 31 calls a "
          "state, median block [lowest … highest block]")
    for ck in (128, 1024):
        C = ck * 1024
        U = C // 4
        for nseq, n in ((1, 1), (1, 6), (4, 3), (4, 6), (1, 16)):
            M = nseq * n
            pl, rg = rand_cache(nseq, U, 0, 2)
            seqs = seqs_t(sum(([sq, C - n, sq * n, n] for sq in range(nseq)), []))
            q8, wq = m.query(torch.randn(M, 32, 128, device=dev).bfloat16(),
                             m.weights(torch.randn(M, 4096, device=dev).bfloat16(), W))
            ws = torch.empty(m.ws_bytes(M, C - 1, 2, False), dtype=torch.uint8, device=dev)

            def call():
                return m.select(q8, wq, seqs, C - 1, False, pl, rg, 0, 2, ws)
            res, ts = [], ([], [])
            for on in (False, True):
                m.set_patch("idx_hist_cpa", on)
                ws.fill_(0xA5)
                c = call()
                torch.cuda.synchronize()
                res.append((ws.clone(), c.clone()))
            for _ in range(5):
                for on in (False, True):
                    m.set_patch("idx_hist_cpa", on)
                    ts[on].append(block(call))
            name = f"context {ck}K, {nseq} × {n} rows"
            wrote = int((res[0][0] != 0xA5).sum())
            eq = same(f"{name}: workspace ({wrote:,} B written) and lists, off == on",
                      torch.cat([res[0][0], res[0][1].view(torch.uint8).flatten()]),
                      torch.cat([res[1][0], res[1][1].view(torch.uint8).flatten()]))
            if wrote == 0:
                FAIL.append(name + ": nothing written")
            md = [statistics.median(t) for t in ts]
            print(f"       {'same' if eq else 'DIFF'}  off {md[0]:.4f} [{min(ts[0]):.4f} … {max(ts[0]):.4f}] ms → on "
                  f"{md[1]:.4f} [{min(ts[1]):.4f} … {max(ts[1]):.4f}] ms ({(md[1] / md[0] - 1) * 100:+.2f} %; "
                  f"{'inside' if md[1] <= max(ts[0]) else 'above'} the base's blocks)")
            del pl, rg, ws, res
            torch.cuda.empty_cache()
    m.set_patch("idx_hist_cpa", True)


if a.stack:
    stack()
    print(f"[indexer stack] {'FAIL: ' + ', '.join(FAIL) if FAIL else 'all bitwise'}")
    sys.exit(1 if FAIL else 0)
if a.time:
    timing()
else:
    checks()
    print(f"[indexer] {'FAIL: ' + ', '.join(FAIL) if FAIL else 'all checks passed'}")
    sys.exit(1 if FAIL else 0)
