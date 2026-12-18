# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused V4.1 HC transition: expand (in place) + next mixes + delayed collapse.

One sublayer boundary of DeepSeek-V4.1 is

    residual = expand(y, residual, post, comb)
    pre', post', comb' = sinkhorn(norm_proj(residual, fn_next))
    inputs = rms_norm(collapse(residual, pre_delayed)) * norm_weight

which previously took five launches and a fresh [T, 4, H] FP32 residual. Here
K1 updates the residual in place and emits fixed-order partial reductions; K2
finishes the mixes, Sinkhorn and the normalized FP16 collapse. Reduction order
is fixed per row, so M1..M6 graphs produce identical routes for a token.
"""

import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

H = 5120
COLS = 256
CHUNKS = H // COLS  # 20


@triton.jit
def _transition_parts(
    residual,
    y,
    post,
    comb,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    t, chunk = tl.program_id(0), tl.program_id(1)
    col = chunk * COLS + tl.arange(0, COLS)
    base = residual + t * 4 * H
    r0 = tl.load(base + 0 * H + col)
    r1 = tl.load(base + 1 * H + col)
    r2 = tl.load(base + 2 * H + col)
    r3 = tl.load(base + 3 * H + col)
    yv = tl.load(y + t * H + col).to(tl.float32)
    cb = comb + t * 16
    pb = post + t * 4
    # comb[source * 4 + output], same as the reference expand.
    n0 = (
        tl.load(cb + 0) * r0
        + tl.load(cb + 4) * r1
        + tl.load(cb + 8) * r2
        + tl.load(cb + 12) * r3
        + tl.load(pb + 0) * yv
    )
    n1 = (
        tl.load(cb + 1) * r0
        + tl.load(cb + 5) * r1
        + tl.load(cb + 9) * r2
        + tl.load(cb + 13) * r3
        + tl.load(pb + 1) * yv
    )
    n2 = (
        tl.load(cb + 2) * r0
        + tl.load(cb + 6) * r1
        + tl.load(cb + 10) * r2
        + tl.load(cb + 14) * r3
        + tl.load(pb + 2) * yv
    )
    n3 = (
        tl.load(cb + 3) * r0
        + tl.load(cb + 7) * r1
        + tl.load(cb + 11) * r2
        + tl.load(cb + 15) * r3
        + tl.load(pb + 3) * yv
    )
    tl.store(base + 0 * H + col, n0)
    tl.store(base + 1 * H + col, n1)
    tl.store(base + 2 * H + col, n2)
    tl.store(base + 3 * H + col, n3)
    pc = cpre + t * 4
    coll = (
        n0 * tl.load(pc + 0)
        + n1 * tl.load(pc + 1)
        + n2 * tl.load(pc + 2)
        + n3 * tl.load(pc + 3)
    )
    tl.store(cbuf + t * H + col, coll)
    tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 0))
    if MIX:
        tl.store(
            squares + t * CHUNKS + chunk,
            tl.sum(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3, 0),
        )
        for r in tl.static_range(24):
            w = fn + r * 4 * H
            d = (
                tl.load(w + 0 * H + col) * n0
                + tl.load(w + 1 * H + col) * n1
                + tl.load(w + 2 * H + col) * n2
                + tl.load(w + 3 * H + col) * n3
            )
            tl.store(dots + (t * CHUNKS + chunk) * 24 + r, tl.sum(d, 0))


COLS_T = 128
CHUNKS_T = H // COLS_T  # 40
TOK_T = 16
_TOKEN_BLOCKED = envs.VLLM_V41_HC_TOKEN_BLOCKED == "1"


@triton.jit(do_not_specialize=["TOKENS"])
def _transition_parts_tok(
    residual,
    y,
    post,
    comb,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    TOKENS,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
    TOK: tl.constexpr,
):
    block, chunk = tl.program_id(0), tl.program_id(1)
    t = block * TOK + tl.arange(0, TOK)
    live = t < TOKENS
    col = chunk * COLS + tl.arange(0, COLS)
    m2 = live[:, None]
    base = residual + t[:, None].to(tl.int64) * 4 * H + col[None, :]
    r0 = tl.load(base + 0 * H, m2, 0.0)
    r1 = tl.load(base + 1 * H, m2, 0.0)
    r2 = tl.load(base + 2 * H, m2, 0.0)
    r3 = tl.load(base + 3 * H, m2, 0.0)
    yv = tl.load(y + t[:, None] * H + col[None, :], m2, 0.0).to(tl.float32)
    cb = comb + t * 16
    pb = post + t * 4
    pc = cpre + t * 4
    coll = tl.zeros((TOK, COLS), tl.float32)
    sq = tl.zeros((TOK,), tl.float32)
    acc = tl.zeros((TOK, 32), tl.float32)
    r32 = tl.arange(0, 32)
    for o in tl.static_range(4):
        n = (
            tl.load(cb + o, live, 0.0)[:, None] * r0
            + tl.load(cb + 4 + o, live, 0.0)[:, None] * r1
            + tl.load(cb + 8 + o, live, 0.0)[:, None] * r2
            + tl.load(cb + 12 + o, live, 0.0)[:, None] * r3
            + tl.load(pb + o, live, 0.0)[:, None] * yv
        )
        tl.store(base + o * H, n, m2)
        coll += n * tl.load(pc + o, live, 0.0)[:, None]
        if MIX:
            sq += tl.sum(n * n, 1)
            w = tl.load(
                fn + r32[None, :] * 4 * H + o * H + col[:, None],
                (r32 < 24)[None, :],
                0.0,
            )  # [COLS, 32]
            acc += tl.dot(n, w, allow_tf32=False)
    tl.store(cbuf + t[:, None] * H + col[None, :], coll, m2)
    tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 1), live)
    if MIX:
        tl.store(squares + t * CHUNKS + chunk, sq, live)
        tl.store(
            dots + (t[:, None] * CHUNKS + chunk) * 24 + r32[None, :],
            acc,
            m2 & (r32 < 24)[None, :],
        )


@triton.jit
def _transition_finish(
    dots,
    squares,
    csquares,
    cbuf,
    norm,
    out,
    scale,
    base,
    pre,
    post,
    comb,
    MIX: tl.constexpr,
    H: tl.constexpr,
    CHUNKS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    total = tl.full((), 0, tl.float32)
    for c in range(CHUNKS):
        total += tl.load(csquares + t * CHUNKS + c)
    inv = tl.rsqrt(total / H + NORM_EPS)
    for first in range(0, H, BLOCK):
        col = first + tl.arange(0, BLOCK)
        v = tl.load(cbuf + t * H + col) * inv * tl.load(norm + col)
        tl.store(out + t * H + col, v.to(tl.float16))
    if MIX:
        i = tl.arange(0, 4)
        sq = tl.full((), 0, tl.float32)
        for c in range(CHUNKS):
            sq += tl.load(squares + t * CHUNKS + c)
        rs = tl.rsqrt(sq / (4 * H) + NORM_EPS)
        p = tl.zeros((4,), tl.float32)
        q = tl.zeros((4,), tl.float32)
        location = i[:, None] * 4 + i[None, :]
        m = tl.zeros((4, 4), tl.float32)
        for c in range(CHUNKS):
            row = dots + (t * CHUNKS + c) * 24
            p += tl.load(row + i)
            q += tl.load(row + 4 + i)
            m += tl.load(row + 8 + location)
        p = p * rs * tl.load(scale) + tl.load(base + i)
        q = q * rs * tl.load(scale + 1) + tl.load(base + 4 + i)
        tl.store(pre + t * 4 + i, tl.sigmoid(p) + HC_EPS)
        tl.store(post + t * 4 + i, 2.0 * tl.sigmoid(q))
        value = m * rs * tl.load(scale + 2) + tl.load(base + 8 + location)
        value = tl.exp(value - tl.max(value, 1)[:, None])
        value = value / tl.sum(value, 1)[:, None] + HC_EPS
        value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
        for _ in range(ITERS - 1):
            value = value / (tl.sum(value, 1)[:, None] + HC_EPS)
            value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
        tl.store(comb + t * 16 + location, value)


_WINDOW = int(envs.VLLM_V41_HC_WINDOW)
COLS2 = int(envs.VLLM_V41_HC_COLS)
CHUNKS2 = H // COLS2
PARTS_WARPS = int(envs.VLLM_V41_HC_PW)
FINISH_WARPS = int(envs.VLLM_V41_HC_FW)
_V2 = envs.VLLM_V41_HC_V2 == "1"


@triton.jit
def _transition_parts2(
    residual,
    y,
    post,
    comb,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    TOK: tl.constexpr,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    # One program per column chunk serves every token, so fn is read once.
    chunk = tl.program_id(0)
    col = chunk * COLS + tl.arange(0, COLS)
    s4 = tl.arange(0, 4)
    r32 = tl.arange(0, 32)
    if MIX:
        w = tl.load(
            fn + (r32[:, None, None] * 4 + s4[None, :, None]) * H + col[None, None, :],
            mask=(r32 < 24)[:, None, None],
            other=0.0,
        )
    for t in tl.static_range(TOK):
        base = residual + t * 4 * H
        r = tl.load(base + s4[:, None] * H + col[None, :])  # [4, COLS] source
        yv = tl.load(y + t * H + col).to(tl.float32)
        cb = tl.load(comb + t * 16 + s4[:, None] * 4 + s4[None, :])  # [src, out]
        pb = tl.load(post + t * 4 + s4)
        # n[o, c] = sum_s comb[s, o] * r[s, c] + post[o] * y[c]
        n = tl.sum(cb[:, :, None] * r[:, None, :], 0) + pb[:, None] * yv[None, :]
        tl.store(base + s4[:, None] * H + col[None, :], n)
        pc = tl.load(cpre + t * 4 + s4)
        coll = tl.sum(n * pc[:, None], 0)
        tl.store(cbuf + t * H + col, coll)
        tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 0))
        if MIX:
            tl.store(squares + t * CHUNKS + chunk, tl.sum(tl.sum(n * n, 1), 0))
            d = tl.sum(tl.sum(w * n[None, :, :], 2), 1)
            tl.store(dots + (t * CHUNKS + chunk) * 24 + r32, d, mask=r32 < 24)


@triton.jit
def _transition_finish2(
    dots,
    squares,
    csquares,
    cbuf,
    norm,
    out,
    scale,
    base,
    pre,
    post,
    comb,
    MIX: tl.constexpr,
    H: tl.constexpr,
    CHUNKS: tl.constexpr,
    CP2: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t, part = tl.program_id(0), tl.program_id(1)
    c = tl.arange(0, CP2)
    cm = c < CHUNKS
    total = tl.sum(tl.load(csquares + t * CHUNKS + c, mask=cm, other=0.0), 0)
    inv = tl.rsqrt(total / H + NORM_EPS)
    col = part * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(cbuf + t * H + col) * inv * tl.load(norm + col)
    tl.store(out + t * H + col, v.to(tl.float16))
    if MIX:  # noqa: SIM102
        if part == 0:
            i = tl.arange(0, 4)
            sq = tl.sum(tl.load(squares + t * CHUNKS + c, mask=cm, other=0.0), 0)
            rs = tl.rsqrt(sq / (4 * H) + NORM_EPS)
            r32 = tl.arange(0, 32)
            tile = tl.load(
                dots + (t * CHUNKS + c[:, None]) * 24 + r32[None, :],
                mask=cm[:, None] & (r32 < 24)[None, :],
                other=0.0,
            )
            acc = tl.sum(tile, 0)  # [32]
            location = i[:, None] * 4 + i[None, :]
            p = tl.sum(tl.where(r32[None, :] == i[:, None], acc[None, :], 0.0), 1)
            q = tl.sum(tl.where(r32[None, :] == (i[:, None] + 4), acc[None, :], 0.0), 1)
            m = tl.sum(
                tl.where(
                    r32[None, None, :] == (location[:, :, None] + 8),
                    acc[None, None, :],
                    0.0,
                ),
                2,
            )
            p = p * rs * tl.load(scale) + tl.load(base + i)
            q = q * rs * tl.load(scale + 1) + tl.load(base + 4 + i)
            tl.store(pre + t * 4 + i, tl.sigmoid(p) + HC_EPS)
            tl.store(post + t * 4 + i, 2.0 * tl.sigmoid(q))
            value = m * rs * tl.load(scale + 2) + tl.load(base + 8 + location)
            value = tl.exp(value - tl.max(value, 1)[:, None])
            value = value / tl.sum(value, 1)[:, None] + HC_EPS
            value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
            for _ in range(ITERS - 1):
                value = value / (tl.sum(value, 1)[:, None] + HC_EPS)
                value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
            tl.store(comb + t * 16 + location, value)


def hc_transition(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn=None,
    scale=None,
    base=None,
    *,
    norm_eps=1e-20,
    hc_eps=1e-6,
    iters=20,
):
    """In-place expand; returns (inputs_fp16, (pre, post, comb) or None)."""
    tokens = residual.shape[0]
    if (
        residual.shape != (tokens, 4, H)
        or residual.dtype != torch.float32
        or not residual.is_contiguous()
        or y.shape != (tokens, H)
        or not y.is_contiguous()
    ):
        raise ValueError("V4.1 fused HC transition requires FP32 [T, 4, 5120]")
    mix = fn is not None
    device = residual.device
    if _FUSE_TRANSITION and _V3 and 0 < tokens <= _FT_TOKENS:
        return _hc_transition_fused(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
        )
    if _V3 and 0 < tokens <= 8:
        return _hc_transition3(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
        )
    if _CUDA and 0 < tokens <= 8 and _cuda_ready():
        return _hc_transition_cuda(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
        )
    if _V2 and 0 < tokens <= 8:
        return _hc_transition2(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
        )
    if _TOKEN_BLOCKED and tokens > 8:
        return _hc_transition_tok(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
        )
    # Per-token kernels: process bounded windows so the FP32 collapse buffer
    # does not scale with the prefill chunk.
    window = min(tokens, _WINDOW)
    cbuf = torch.empty(window, H, dtype=torch.float32, device=device)
    csq = torch.empty(window, CHUNKS, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(window, CHUNKS, 24, dtype=torch.float32, device=device)
        sq = torch.empty(window, CHUNKS, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = csq
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    for a in range(0, tokens, window):
        b = min(a + window, tokens)
        n = b - a
        if mix:
            pre_w, post_w, comb_w = pre[a:b], post_n[a:b], comb_n[a:b]
        else:
            pre_w = post_w = comb_w = csq
        _transition_parts[(n, CHUNKS)](
            residual[a:b],
            y[a:b],
            post[a:b],
            comb[a:b],
            fn if mix else post,
            collapse_pre[a:b],
            cbuf,
            dots,
            sq,
            csq,
            MIX=mix,
            H=H,
            COLS=COLS,
            CHUNKS=CHUNKS,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _transition_finish[(n,)](
            dots,
            sq,
            csq,
            cbuf,
            norm_weight,
            out[a:b],
            scale if mix else csq,
            base if mix else csq,
            pre_w,
            post_w,
            comb_w,
            MIX=mix,
            H=H,
            CHUNKS=CHUNKS,
            NORM_EPS=norm_eps,
            HC_EPS=hc_eps,
            ITERS=iters,
            BLOCK=1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, ((pre, post_n, comb_n) if mix else None)


def _hc_transition_tok(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn,
    scale,
    base,
    norm_eps,
    hc_eps,
    iters,
):
    tokens = residual.shape[0]
    mix = fn is not None
    device = residual.device
    window = min(tokens, _WINDOW)
    cbuf = torch.empty(window, H, dtype=torch.float32, device=device)
    csq = torch.empty(window, CHUNKS_T, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(window, CHUNKS_T, 24, dtype=torch.float32, device=device)
        sq = torch.empty(window, CHUNKS_T, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = csq
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    for a in range(0, tokens, window):
        b = min(a + window, tokens)
        n = b - a
        if mix:
            pre_w, post_w, comb_w = pre[a:b], post_n[a:b], comb_n[a:b]
        else:
            pre_w = post_w = comb_w = csq
        _transition_parts_tok[(triton.cdiv(n, TOK_T), CHUNKS_T)](
            residual[a:b],
            y[a:b],
            post[a:b],
            comb[a:b],
            fn if mix else post,
            collapse_pre[a:b],
            cbuf,
            dots,
            sq,
            csq,
            n,
            MIX=mix,
            H=H,
            COLS=COLS_T,
            CHUNKS=CHUNKS_T,
            TOK=TOK_T,
            num_warps=8,
            enable_fp_fusion=False,
        )
        _transition_finish[(n,)](
            dots,
            sq,
            csq,
            cbuf,
            norm_weight,
            out[a:b],
            scale if mix else csq,
            base if mix else csq,
            pre_w,
            post_w,
            comb_w,
            MIX=mix,
            H=H,
            CHUNKS=CHUNKS_T,
            NORM_EPS=norm_eps,
            HC_EPS=hc_eps,
            ITERS=iters,
            BLOCK=1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, ((pre, post_n, comb_n) if mix else None)


def _hc_transition2(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn,
    scale,
    base,
    norm_eps,
    hc_eps,
    iters,
):
    tokens = residual.shape[0]
    mix = fn is not None
    device = residual.device
    cbuf = torch.empty(tokens, H, dtype=torch.float32, device=device)
    csq = torch.empty(tokens, CHUNKS2, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(tokens, CHUNKS2, 24, dtype=torch.float32, device=device)
        sq = torch.empty(tokens, CHUNKS2, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = pre = post_n = comb_n = csq
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    _transition_parts2[(CHUNKS2,)](
        residual,
        y,
        post,
        comb,
        fn if mix else post,
        collapse_pre,
        cbuf,
        dots,
        sq,
        csq,
        TOK=tokens,
        MIX=mix,
        H=H,
        COLS=COLS2,
        CHUNKS=CHUNKS2,
        num_warps=PARTS_WARPS,
        enable_fp_fusion=False,
    )
    _transition_finish2[(tokens, H // 1024)](
        dots,
        sq,
        csq,
        cbuf,
        norm_weight,
        out,
        scale if mix else csq,
        base if mix else csq,
        pre,
        post_n,
        comb_n,
        MIX=mix,
        H=H,
        CHUNKS=CHUNKS2,
        CP2=triton.next_power_of_2(CHUNKS2),
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        ITERS=iters,
        BLOCK=1024,
        num_warps=FINISH_WARPS,
        enable_fp_fusion=False,
    )
    return out, ((pre, post_n, comb_n) if mix else None)


_CUDA = envs.VLLM_V41_HC_CUDA == "1"


def _cuda_ready():
    from vllm.model_executor.layers.quantization.gguf_v41_moe import _expert_major_ready

    return _expert_major_ready() and hasattr(torch.ops.v41k, "hc_transition")


def _hc_transition_cuda(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn,
    scale,
    base,
    norm_eps,
    hc_eps,
    iters,
):
    tokens = residual.shape[0]
    mix = fn is not None
    device = residual.device
    chunks = H // 32
    cbuf = torch.empty(tokens, H, dtype=torch.float32, device=device)
    csq = torch.empty(tokens, chunks, dtype=torch.float32, device=device)
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    if mix:
        dots = torch.empty(tokens, chunks, 24, dtype=torch.float32, device=device)
        sq = torch.empty(tokens, chunks, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = pre = post_n = comb_n = None
    torch.ops.v41k.hc_transition(
        residual,
        y,
        post.contiguous(),
        comb.contiguous(),
        collapse_pre.contiguous(),
        norm_weight,
        out,
        cbuf,
        csq,
        fn,
        scale,
        base,
        dots,
        sq,
        pre,
        post_n,
        comb_n,
        norm_eps,
        hc_eps,
        iters,
    )
    return out, ((pre, post_n, comb_n) if mix else None)


_V3 = envs.VLLM_V41_HC_V3 == "1"
_V3_GROUPS = int(envs.VLLM_V41_HC_V3_GROUPS)


@triton.jit
def _v3_new_residual(residual, y, post, comb, t, col, H: tl.constexpr):
    base = residual + t * 4 * H
    r0 = tl.load(base + 0 * H + col)
    r1 = tl.load(base + 1 * H + col)
    r2 = tl.load(base + 2 * H + col)
    r3 = tl.load(base + 3 * H + col)
    yv = tl.load(y + t * H + col).to(tl.float32)
    cb = comb + t * 16
    pb = post + t * 4
    n0 = (
        tl.load(cb + 0) * r0
        + tl.load(cb + 4) * r1
        + tl.load(cb + 8) * r2
        + tl.load(cb + 12) * r3
        + tl.load(pb + 0) * yv
    )
    n1 = (
        tl.load(cb + 1) * r0
        + tl.load(cb + 5) * r1
        + tl.load(cb + 9) * r2
        + tl.load(cb + 13) * r3
        + tl.load(pb + 1) * yv
    )
    n2 = (
        tl.load(cb + 2) * r0
        + tl.load(cb + 6) * r1
        + tl.load(cb + 10) * r2
        + tl.load(cb + 14) * r3
        + tl.load(pb + 2) * yv
    )
    n3 = (
        tl.load(cb + 3) * r0
        + tl.load(cb + 7) * r1
        + tl.load(cb + 11) * r2
        + tl.load(cb + 15) * r3
        + tl.load(pb + 3) * yv
    )
    return n0, n1, n2, n3


@triton.jit
def _transition_parts3(
    residual,
    y,
    post,
    comb,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
    ROWS: tl.constexpr,
):
    # v1 arithmetic, but the 24 fn rows are split over program_id(2) and the
    # residual is left untouched here (finish3 stores the identical update).
    t, chunk, grp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = chunk * COLS + tl.arange(0, COLS)
    n0, n1, n2, n3 = _v3_new_residual(residual, y, post, comb, t, col, H)
    if grp == 0:
        pc = cpre + t * 4
        coll = (
            n0 * tl.load(pc + 0)
            + n1 * tl.load(pc + 1)
            + n2 * tl.load(pc + 2)
            + n3 * tl.load(pc + 3)
        )
        tl.store(cbuf + t * H + col, coll)
        tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 0))
        if MIX:
            tl.store(
                squares + t * CHUNKS + chunk,
                tl.sum(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3, 0),
            )
    if MIX:
        for i in tl.static_range(ROWS):
            r = grp * ROWS + i
            w = fn + r * 4 * H
            d = (
                tl.load(w + 0 * H + col) * n0
                + tl.load(w + 1 * H + col) * n1
                + tl.load(w + 2 * H + col) * n2
                + tl.load(w + 3 * H + col) * n3
            )
            tl.store(dots + (t * CHUNKS + chunk) * 24 + r, tl.sum(d, 0))


@triton.jit
def _transition_finish3(
    residual,
    y,
    post_in,
    comb_in,
    dots,
    squares,
    csquares,
    cbuf,
    norm,
    out,
    scale,
    base,
    pre,
    post,
    comb,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
):
    t, chunk = tl.program_id(0), tl.program_id(1)
    col = chunk * COLS + tl.arange(0, COLS)
    n0, n1, n2, n3 = _v3_new_residual(residual, y, post_in, comb_in, t, col, H)
    rb = residual + t * 4 * H
    total = tl.full((), 0, tl.float32)
    for c in tl.static_range(CHUNKS):
        total += tl.load(csquares + t * CHUNKS + c)
    inv = tl.rsqrt(total / H + NORM_EPS)
    v = tl.load(cbuf + t * H + col) * inv * tl.load(norm + col)
    tl.store(out + t * H + col, v.to(tl.float16))
    if MIX:  # noqa: SIM102
        if chunk == 0:
            i = tl.arange(0, 4)
            sq = tl.full((), 0, tl.float32)
            for c in tl.static_range(CHUNKS):
                sq += tl.load(squares + t * CHUNKS + c)
            rs = tl.rsqrt(sq / (4 * H) + NORM_EPS)
            p = tl.zeros((4,), tl.float32)
            q = tl.zeros((4,), tl.float32)
            location = i[:, None] * 4 + i[None, :]
            m = tl.zeros((4, 4), tl.float32)
            for c in tl.static_range(CHUNKS):
                row = dots + (t * CHUNKS + c) * 24
                p += tl.load(row + i)
                q += tl.load(row + 4 + i)
                m += tl.load(row + 8 + location)
            p = p * rs * tl.load(scale) + tl.load(base + i)
            q = q * rs * tl.load(scale + 1) + tl.load(base + 4 + i)
            tl.store(pre + t * 4 + i, tl.sigmoid(p) + HC_EPS)
            tl.store(post + t * 4 + i, 2.0 * tl.sigmoid(q))
            value = m * rs * tl.load(scale + 2) + tl.load(base + 8 + location)
            value = tl.exp(value - tl.max(value, 1)[:, None])
            value = value / tl.sum(value, 1)[:, None] + HC_EPS
            value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
            for _ in range(ITERS - 1):
                value = value / (tl.sum(value, 1)[:, None] + HC_EPS)
                value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
            tl.store(comb + t * 16 + location, value)
    # Every program has read its residual chunk (n above) before storing it.
    tl.store(rb + 0 * H + col, n0)
    tl.store(rb + 1 * H + col, n1)
    tl.store(rb + 2 * H + col, n2)
    tl.store(rb + 3 * H + col, n3)


def _hc_transition3(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn,
    scale,
    base,
    norm_eps,
    hc_eps,
    iters,
):
    tokens = residual.shape[0]
    mix = fn is not None
    device = residual.device
    cbuf = torch.empty(tokens, H, dtype=torch.float32, device=device)
    csq = torch.empty(tokens, CHUNKS, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(tokens, CHUNKS, 24, dtype=torch.float32, device=device)
        sq = torch.empty(tokens, CHUNKS, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = pre = post_n = comb_n = csq
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    groups = _V3_GROUPS if mix else 1
    _transition_parts3[(tokens, CHUNKS, groups)](
        residual,
        y,
        post,
        comb,
        fn if mix else post,
        collapse_pre,
        cbuf,
        dots,
        sq,
        csq,
        MIX=mix,
        H=H,
        COLS=COLS,
        CHUNKS=CHUNKS,
        ROWS=24 // groups,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _transition_finish3[(tokens, CHUNKS)](
        residual,
        y,
        post,
        comb,
        dots,
        sq,
        csq,
        cbuf,
        norm_weight,
        out,
        scale if mix else csq,
        base if mix else csq,
        pre,
        post_n,
        comb_n,
        MIX=mix,
        H=H,
        COLS=COLS,
        CHUNKS=CHUNKS,
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        ITERS=iters,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out, ((pre, post_n, comb_n) if mix else None)


# --- VLLM_V41_FUSE_TRANSITION: parts3 + finish3 in one launch -----------------
#
# Same grid and phase-1 arithmetic as _transition_parts3. Instead of a second
# launch, every CTA takes ONE ticket (relaxed atomics on small per-device
# counters, ordered by a fence on each side) and the last arrivals do the work
# finish3 did, with finish3's arithmetic and summation order:
#   * last of the GROUPS CTAs of (token, chunk): stores the updated residual
#     chunk (every group has read the old one by then);
#   * last of the CHUNKS group-0 CTAs of a token: sums csquares in order and
#     writes the whole normalized FP16 collapse row (1024-column blocks, two
#     blocks' loads in flight per round);
#   * last of all CHUNKS * GROUPS CTAs of a token (MIX): the mixes and the
#     Sinkhorn, i.e. finish3's chunk==0 block.
# One packed word per token counts both of the last two (group-0 arrivals in
# the high half, all arrivals in the low half), and the (token, chunk) count
# rides in the same atomic instruction, so a CTA pays one fence + atomic round
# trip, not one per finisher. Each finisher re-arms its count with a
# fire-and-forget atomic, so the counters are zero between launches (CUDA-graph
# replays included). Counters live outside any graph pool.
#
# v1 (6bc7af9) was slower than the two launches on the GPU: its NORM finisher
# walked 20 column chunks with each chunk's loads issued after the previous
# chunk's store (no restrict: about 20 serial L2 round trips), and the MIX
# finisher sat behind two ticket rounds plus an exchange-and-fence take.

_FUSE_TRANSITION = envs.VLLM_V41_FUSE_TRANSITION == "1"
_FT_TOKENS = 6  # the decode CUDA-graph sizes; one wave at 6 x 20 x 8 CTAs
_FT_LINE = 32  # int32 per 128-byte line: one line per token and counter kind
_FT_CHUNK_AT = _FT_TOKENS * _FT_LINE
_FT_SLOTS = 2 * _FT_TOKENS * _FT_LINE
_FT_NORM_BLOCK = 1024
# The interpreter runs programs one by one and has no inline PTX.
_FT_FENCE = os.environ.get("TRITON_INTERPRET", "0") != "1"
# sm_70: 40 registers -> 12 CTAs/SM, so 6 x 20 x 8 = 960 CTAs are one wave on
# 80 SMs. Variants for timing (benchmarks/deepseek_v41/small_fuse_check.py
# --transition-variants) set these module attributes; outputs are identical.
_FT_MAXNREG = 40
_FT_EARLY = True  # 3 fn rows per CTA: issue all 12 row loads before any store
_FT_NORM_PAIRS = True  # NORM finisher: two 1024-column blocks per round
_FT_QUAD = True  # Sinkhorn on 2x2 quadrants (same sums; half the shuffle levels)
_FT_COUNTERS: dict = {}
_FT_LOGGED = False
_FT_CAPTURE_WARNED = False


@triton.jit
def _ft_fence(FENCE: tl.constexpr):
    if FENCE:
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.u32 $0, 0;",
            "=r",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _ft_store_residual(residual, n0, n1, n2, n3, t, col, H: tl.constexpr):
    rb = residual + t * 4 * H
    tl.store(rb + 0 * H + col, n0)
    tl.store(rb + 1 * H + col, n1)
    tl.store(rb + 2 * H + col, n2)
    tl.store(rb + 3 * H + col, n3)


@triton.jit
def _ft_dot(w, col, n0, n1, n2, n3, H: tl.constexpr):
    # parts3's row expression (same operand order; no FMA contraction).
    return (
        tl.load(w + 0 * H + col) * n0
        + tl.load(w + 1 * H + col) * n1
        + tl.load(w + 2 * H + col) * n2
        + tl.load(w + 3 * H + col) * n3
    )


@triton.jit
def _ft_norm_block(cbuf, norm, out, t, inv, b, H: tl.constexpr, BLOCK: tl.constexpr):
    cc = b * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(cbuf + t * H + cc, cache_modifier=".cg") * inv * tl.load(norm + cc)
    tl.store(out + t * H + cc, v.to(tl.float16))


@triton.jit
def _ft_norm(
    csquares,
    cbuf,
    norm,
    out,
    t,
    H: tl.constexpr,
    CHUNKS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    PAIRS: tl.constexpr,
):
    # finish3's collapse for the whole row: csquares summed in chunk order,
    # then (cbuf * inv) * norm per element, in 1024-column blocks.
    total = tl.full((), 0, tl.float32)
    for c in tl.static_range(CHUNKS):
        total += tl.load(csquares + t * CHUNKS + c, cache_modifier=".cg")
    inv = tl.rsqrt(total / H + NORM_EPS)
    BLOCKS: tl.constexpr = H // BLOCK
    if PAIRS:
        # Both blocks' loads precede both stores (a load after a store to an
        # unknown address waits for it).
        cols = tl.arange(0, BLOCK)
        for b in tl.static_range(0, BLOCKS - 1, 2):
            ca = b * BLOCK + cols
            cb = ca + BLOCK
            va = tl.load(cbuf + t * H + ca, cache_modifier=".cg")
            na = tl.load(norm + ca)
            vb = tl.load(cbuf + t * H + cb, cache_modifier=".cg")
            nb = tl.load(norm + cb)
            tl.store(out + t * H + ca, (va * inv * na).to(tl.float16))
            tl.store(out + t * H + cb, (vb * inv * nb).to(tl.float16))
        if BLOCKS % 2 == 1:
            _ft_norm_block(cbuf, norm, out, t, inv, BLOCKS - 1, H, BLOCK)
    else:
        for b in tl.static_range(BLOCKS):
            _ft_norm_block(cbuf, norm, out, t, inv, b, H, BLOCK)


@triton.jit
def _ft_sinkhorn_quad(
    v00, v01, v10, v11, comb, t, l00, HC_EPS: tl.constexpr, ITERS: tl.constexpr
):
    # finish3's Sinkhorn on the 4x4 matrix held as four 2x2 quadrants,
    # v_ab[r][c] = value[r + 2a][c + 2b]. In finish3 (TTGIR/SASS, sm_70) a row
    # sum is a 4-lane butterfly over j (shuffle xor 2, then xor 1), so every
    # lane gets (v[i][0] + v[i][2]) + (v[i][1] + v[i][3]); a column sum is the
    # same over i (xor 8, then xor 4): (v[0][j] + v[2][j]) + (v[1][j] + v[3][j]).
    # Here the inner pair is one elementwise add of two quadrants and the outer
    # pair a 2-element sum, so the sums (and every other operation) are the
    # same: one shuffle level per half-step instead of two. Max is exact.
    mx0 = tl.maximum(tl.max(v00, 1), tl.max(v01, 1))
    mx1 = tl.maximum(tl.max(v10, 1), tl.max(v11, 1))
    v00 = tl.exp(v00 - mx0[:, None])
    v01 = tl.exp(v01 - mx0[:, None])
    v10 = tl.exp(v10 - mx1[:, None])
    v11 = tl.exp(v11 - mx1[:, None])
    s0 = tl.sum(v00 + v01, 1)[:, None]
    s1 = tl.sum(v10 + v11, 1)[:, None]
    v00 = v00 / s0 + HC_EPS
    v01 = v01 / s0 + HC_EPS
    v10 = v10 / s1 + HC_EPS
    v11 = v11 / s1 + HC_EPS
    c0 = tl.sum(v00 + v10, 0)[None, :] + HC_EPS
    c1 = tl.sum(v01 + v11, 0)[None, :] + HC_EPS
    v00 = v00 / c0
    v10 = v10 / c0
    v01 = v01 / c1
    v11 = v11 / c1
    for _ in range(ITERS - 1):
        s0 = tl.sum(v00 + v01, 1)[:, None] + HC_EPS
        s1 = tl.sum(v10 + v11, 1)[:, None] + HC_EPS
        v00 = v00 / s0
        v01 = v01 / s0
        v10 = v10 / s1
        v11 = v11 / s1
        c0 = tl.sum(v00 + v10, 0)[None, :] + HC_EPS
        c1 = tl.sum(v01 + v11, 0)[None, :] + HC_EPS
        v00 = v00 / c0
        v10 = v10 / c0
        v01 = v01 / c1
        v11 = v11 / c1
    cb = comb + t * 16
    tl.store(cb + l00, v00)
    tl.store(cb + l00 + 2, v01)
    tl.store(cb + l00 + 8, v10)
    tl.store(cb + l00 + 10, v11)


@triton.jit
def _ft_mix(
    dots,
    squares,
    scale,
    base,
    pre,
    post,
    comb,
    t,
    H: tl.constexpr,
    CHUNKS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    QUAD: tl.constexpr,
):
    # finish3's MIX block (same arithmetic and order), reading other CTAs'
    # partials via L2. The scale/base loads come first: in finish3 the comb
    # ones follow the pre/post stores and wait for them (one more round trip).
    i = tl.arange(0, 4)
    scale_p = tl.load(scale)
    scale_q = tl.load(scale + 1)
    scale_m = tl.load(scale + 2)
    base_p = tl.load(base + i)
    base_q = tl.load(base + 4 + i)
    if QUAD:
        r2 = tl.arange(0, 2)
        l00 = r2[:, None] * 4 + r2[None, :]
        b00 = tl.load(base + 8 + l00)
        b01 = tl.load(base + 10 + l00)
        b10 = tl.load(base + 16 + l00)
        b11 = tl.load(base + 18 + l00)
    else:
        location = i[:, None] * 4 + i[None, :]
        base_m = tl.load(base + 8 + location)
    sq = tl.full((), 0, tl.float32)
    for c in tl.static_range(CHUNKS):
        sq += tl.load(squares + t * CHUNKS + c, cache_modifier=".cg")
    rs = tl.rsqrt(sq / (4 * H) + NORM_EPS)
    p = tl.zeros((4,), tl.float32)
    q = tl.zeros((4,), tl.float32)
    if QUAD:
        m00 = tl.zeros((2, 2), tl.float32)
        m01 = tl.zeros((2, 2), tl.float32)
        m10 = tl.zeros((2, 2), tl.float32)
        m11 = tl.zeros((2, 2), tl.float32)
        for c in tl.static_range(CHUNKS):
            row = dots + (t * CHUNKS + c) * 24
            p += tl.load(row + i, cache_modifier=".cg")
            q += tl.load(row + 4 + i, cache_modifier=".cg")
            m00 += tl.load(row + 8 + l00, cache_modifier=".cg")
            m01 += tl.load(row + 10 + l00, cache_modifier=".cg")
            m10 += tl.load(row + 16 + l00, cache_modifier=".cg")
            m11 += tl.load(row + 18 + l00, cache_modifier=".cg")
    else:
        m = tl.zeros((4, 4), tl.float32)
        for c in tl.static_range(CHUNKS):
            row = dots + (t * CHUNKS + c) * 24
            p += tl.load(row + i, cache_modifier=".cg")
            q += tl.load(row + 4 + i, cache_modifier=".cg")
            m += tl.load(row + 8 + location, cache_modifier=".cg")
    p = p * rs * scale_p + base_p
    q = q * rs * scale_q + base_q
    tl.store(pre + t * 4 + i, tl.sigmoid(p) + HC_EPS)
    tl.store(post + t * 4 + i, 2.0 * tl.sigmoid(q))
    if QUAD:
        _ft_sinkhorn_quad(
            m00 * rs * scale_m + b00,
            m01 * rs * scale_m + b01,
            m10 * rs * scale_m + b10,
            m11 * rs * scale_m + b11,
            comb,
            t,
            l00,
            HC_EPS,
            ITERS,
        )
    else:
        value = m * rs * scale_m + base_m
        value = tl.exp(value - tl.max(value, 1)[:, None])
        value = value / tl.sum(value, 1)[:, None] + HC_EPS
        value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
        for _ in range(ITERS - 1):
            value = value / (tl.sum(value, 1)[:, None] + HC_EPS)
            value = value / (tl.sum(value, 0)[None, :] + HC_EPS)
        tl.store(comb + t * 16 + location, value)


@triton.jit
def _transition_fused3(
    residual,
    y,
    post_in,
    comb_in,
    fn,
    cpre,
    cbuf,
    dots,
    squares,
    csquares,
    counters,
    norm,
    out,
    scale,
    base,
    pre,
    post,
    comb,
    MIX: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    CHUNKS: tl.constexpr,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    LINE: tl.constexpr,
    CHUNK_AT: tl.constexpr,
    EARLY: tl.constexpr,
    NORM_BLOCK: tl.constexpr,
    NORM_PAIRS: tl.constexpr,
    QUAD: tl.constexpr,
    FENCE: tl.constexpr,
):
    t, chunk, grp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = chunk * COLS + tl.arange(0, COLS)
    # Phase 1: _transition_parts3's values. With EARLY every load (fn rows,
    # collapse weights) is issued before the first store, so the rows cost one
    # L2/DRAM round trip instead of one per row.
    if MIX and EARLY:
        w = fn + (grp * ROWS) * 4 * H
        a0 = tl.load(w + 0 * H + col)
        a1 = tl.load(w + 1 * H + col)
        a2 = tl.load(w + 2 * H + col)
        a3 = tl.load(w + 3 * H + col)
        b0 = tl.load(w + 4 * H + col)
        b1 = tl.load(w + 5 * H + col)
        b2 = tl.load(w + 6 * H + col)
        b3 = tl.load(w + 7 * H + col)
        c0 = tl.load(w + 8 * H + col)
        c1 = tl.load(w + 9 * H + col)
        c2 = tl.load(w + 10 * H + col)
        c3 = tl.load(w + 11 * H + col)
        # volatile: keeps these loads up here instead of sunk into the grp == 0
        # branch, where they would cost group 0 one more round trip.
        pc = cpre + t * 4
        p0 = tl.load(pc + 0, volatile=True)
        p1 = tl.load(pc + 1, volatile=True)
        p2 = tl.load(pc + 2, volatile=True)
        p3 = tl.load(pc + 3, volatile=True)
        n0, n1, n2, n3 = _v3_new_residual(residual, y, post_in, comb_in, t, col, H)
        da = a0 * n0 + a1 * n1 + a2 * n2 + a3 * n3
        db = b0 * n0 + b1 * n1 + b2 * n2 + b3 * n3
        dc = c0 * n0 + c1 * n1 + c2 * n2 + c3 * n3
        if grp == 0:
            coll = n0 * p0 + n1 * p1 + n2 * p2 + n3 * p3
            tl.store(cbuf + t * H + col, coll)
            tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 0))
            tl.store(
                squares + t * CHUNKS + chunk,
                tl.sum(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3, 0),
            )
        row = dots + (t * CHUNKS + chunk) * 24 + grp * ROWS
        tl.store(row + 0, tl.sum(da, 0))
        tl.store(row + 1, tl.sum(db, 0))
        tl.store(row + 2, tl.sum(dc, 0))
    else:
        n0, n1, n2, n3 = _v3_new_residual(residual, y, post_in, comb_in, t, col, H)
        if grp == 0:
            pc = cpre + t * 4
            coll = (
                n0 * tl.load(pc + 0)
                + n1 * tl.load(pc + 1)
                + n2 * tl.load(pc + 2)
                + n3 * tl.load(pc + 3)
            )
            tl.store(cbuf + t * H + col, coll)
            tl.store(csquares + t * CHUNKS + chunk, tl.sum(coll * coll, 0))
            if MIX:
                tl.store(
                    squares + t * CHUNKS + chunk,
                    tl.sum(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3, 0),
                )
        if MIX:
            for i in tl.static_range(ROWS):
                r = grp * ROWS + i
                d = _ft_dot(fn + r * 4 * H, col, n0, n1, n2, n3, H)
                tl.store(dots + (t * CHUNKS + chunk) * 24 + r, tl.sum(d, 0))
    if GROUPS == 1:
        # Sole reader of its residual chunk: store it now.
        _ft_store_residual(residual, n0, n1, n2, n3, t, col, H)
    # One ticket per CTA. Release: CTA barrier, then fence, then relaxed
    # atomics (lane 0: the token word; lane 1: the (token, chunk) count).
    # Acquire: fence after the atomics; the reduction's barrier hands the
    # result to every thread.
    tl.debug_barrier()
    _ft_fence(FENCE)
    lane = tl.arange(0, 128)
    token_word = t * LINE
    chunk_word = CHUNK_AT + t * LINE + chunk
    inc = tl.where(grp == 0, 65536, 0)
    if MIX:
        inc += 1
    live = lane == 0 if GROUPS == 1 else lane < 2
    seen = tl.atomic_add(
        counters + tl.where(lane == 0, token_word, chunk_word),
        tl.where(lane == 0, inc, 1),
        mask=live,
        sem="relaxed",
        scope="gpu",
    )
    _ft_fence(FENCE)
    packed = tl.sum(tl.where(lane == 0, seen * 8, tl.where(live, seen, 0)), 0)
    tok = packed >> 3
    if GROUPS > 1:  # noqa: SIM102
        if (packed & 7) == GROUPS - 1:
            _ft_store_residual(residual, n0, n1, n2, n3, t, col, H)
            tl.atomic_add(counters + chunk_word, -GROUPS, sem="relaxed", scope="gpu")
    if grp == 0:  # noqa: SIM102
        if (tok >> 16) == CHUNKS - 1:
            _ft_norm(
                csquares,
                cbuf,
                norm,
                out,
                t,
                H,
                CHUNKS,
                NORM_EPS,
                NORM_BLOCK,
                NORM_PAIRS,
            )
            tl.atomic_add(
                counters + token_word, -(CHUNKS * 65536), sem="relaxed", scope="gpu"
            )
    if MIX:  # noqa: SIM102
        if (tok & 65535) == CHUNKS * GROUPS - 1:
            _ft_mix(
                dots,
                squares,
                scale,
                base,
                pre,
                post,
                comb,
                t,
                H,
                CHUNKS,
                NORM_EPS,
                HC_EPS,
                ITERS,
                QUAD,
            )
            tl.atomic_add(
                counters + token_word, -(CHUNKS * GROUPS), sem="relaxed", scope="gpu"
            )


def _ft_counters(device):
    """Zeroed int32 tickets for one device, allocated outside graph capture."""
    key = (device.type, device.index)
    counters = _FT_COUNTERS.get(key)
    if counters is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        counters = torch.zeros(_FT_SLOTS, dtype=torch.int32, device=device)
        _FT_COUNTERS[key] = counters
    return counters


def _hc_transition_fused(
    residual,
    y,
    post,
    comb,
    collapse_pre,
    norm_weight,
    fn,
    scale,
    base,
    norm_eps,
    hc_eps,
    iters,
):
    global _FT_LOGGED, _FT_CAPTURE_WARNED
    tokens = residual.shape[0]
    device = residual.device
    counters = _ft_counters(device) if 0 < tokens <= _FT_TOKENS else None
    if counters is None:
        if 0 < tokens <= _FT_TOKENS and not _FT_CAPTURE_WARNED:
            _FT_CAPTURE_WARNED = True
            logger.warning(
                "VLLM_V41_FUSE_TRANSITION=1: first use is inside CUDA-graph "
                "capture, so this graph keeps the two-kernel HC transition. "
                "Run one eager decode step before capture to enable it."
            )
        return _hc_transition3(
            residual,
            y,
            post,
            comb,
            collapse_pre,
            norm_weight,
            fn,
            scale,
            base,
            norm_eps,
            hc_eps,
            iters,
        )
    mix = fn is not None
    groups = _V3_GROUPS if mix else 1
    if not _FT_LOGGED:
        _FT_LOGGED = True
        logger.info(
            "VLLM_V41_FUSE_TRANSITION=1: HC transition parts3+finish3 fused "
            "into one launch (one ticket per CTA, last-arrival finish, "
            "groups=%d).",
            _V3_GROUPS,
        )
    cbuf = torch.empty(tokens, H, dtype=torch.float32, device=device)
    csq = torch.empty(tokens, CHUNKS, dtype=torch.float32, device=device)
    if mix:
        dots = torch.empty(tokens, CHUNKS, 24, dtype=torch.float32, device=device)
        sq = torch.empty(tokens, CHUNKS, dtype=torch.float32, device=device)
        pre = torch.empty(tokens, 4, dtype=torch.float32, device=device)
        post_n = torch.empty_like(pre)
        comb_n = torch.empty(tokens, 4, 4, dtype=torch.float32, device=device)
    else:
        dots = sq = pre = post_n = comb_n = csq
    out = torch.empty(tokens, H, dtype=torch.float16, device=device)
    rows = 24 // groups
    _transition_fused3[(tokens, CHUNKS, groups)](
        residual,
        y,
        post,
        comb,
        fn if mix else post,
        collapse_pre,
        cbuf,
        dots,
        sq,
        csq,
        counters,
        norm_weight,
        out,
        scale if mix else csq,
        base if mix else csq,
        pre,
        post_n,
        comb_n,
        MIX=mix,
        H=H,
        COLS=COLS,
        CHUNKS=CHUNKS,
        ROWS=rows,
        GROUPS=groups,
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        ITERS=iters,
        LINE=_FT_LINE,
        CHUNK_AT=_FT_CHUNK_AT,
        EARLY=_FT_EARLY and rows == 3,
        NORM_BLOCK=_FT_NORM_BLOCK,
        NORM_PAIRS=_FT_NORM_PAIRS,
        QUAD=_FT_QUAD,
        FENCE=_FT_FENCE,
        num_warps=4,
        enable_fp_fusion=False,
        maxnreg=_FT_MAXNREG,
    )
    return out, ((pre, post_n, comb_n) if mix else None)
