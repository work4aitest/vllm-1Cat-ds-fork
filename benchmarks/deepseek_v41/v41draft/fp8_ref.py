# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU oracle for the DSpark draft FP8 GEMV (numpy only, no torch, no GPU).

ref_gemv(x, w, scales, split, bias) computes, in exactly the order of
#1277's v41k fp8_gemv_kernel<M> + fp8_reduce (v41k.cu, "FP8 (e4m3, UE8M0
32x32 block scales) small-M GEMV for the DSpark draft"):
  * lane l of split s walks the 16-code chunks k0 = kbeg + 16 l + 512 j;
  * dot = fmaf chain over the chunk (E4M3 -> fp16 bit placement -> fp32);
  * acc_l = fmaf(dot, scale, acc_l); the xor butterfly 16, 8, 4, 2, 1;
  * direct (split 1, no bias): fp16(partial); else fp16(0 + p_0 + ... + bias).
fmaf is emulated exactly: the product of two float32 is exact in float64,
TwoSum recovers the error of the float64 sum, and the one case where float64
rounding can change the float32 result (the sum lands exactly on a float32
midpoint) is resolved by the error's sign.
"""

import numpy as np

F32 = np.float32


def e4m3_fp16_bits(codes):
    """The fp16 bit pattern the kernels give an E4M3 code: E4M3 x 2^-8."""
    b = codes.astype(np.uint32)
    return (((b & 0x7F) << 7) | ((b & 0x80) << 8)).astype(np.uint16)


def e4m3_decode(codes):
    return e4m3_fp16_bits(codes).view(np.float16).astype(F32)


def ue8m0_scale(e):
    e = e.astype(np.uint32)
    hi = (e + 8) < 255
    a = ((e + 8) << 23).astype(np.uint32).view(F32)
    with np.errstate(over="ignore"):
        b = (e << 23).astype(np.uint32).view(F32) * F32(256.0)
    return np.where(hi, a, b).astype(F32)


def fmaf(a, b, c):
    """Exact float32 fused multiply-add, elementwise (round to nearest even)."""
    a64, b64, c64 = (np.asarray(v, F32).astype(np.float64) for v in (a, b, c))
    p = a64 * b64  # exact: 24 + 24 significant bits
    s = p + c64
    bb = s - p
    t = (p - (s - bb)) + (c64 - bb)  # s + t == p + c exactly (TwoSum)
    with np.errstate(over="ignore", invalid="ignore"):
        r = s.astype(F32)
        up = np.nextafter(r, F32(np.inf))
        down = np.nextafter(r, F32(-np.inf))
        mid_up = (r.astype(np.float64) + up.astype(np.float64)) * 0.5
        mid_dn = (r.astype(np.float64) + down.astype(np.float64)) * 0.5
        r = np.where((s == mid_up) & (t > 0), up, r)
        r = np.where((s == mid_dn) & (t < 0), down, r)
    return r.astype(F32)


def ksplit_of(k, split):
    ksplit = (k + split - 1) // split
    return (ksplit + 15) // 16 * 16


def gemv_split(n, k):
    """fp8_block32_linear's split for its GEMV path (see fp8_linear.py)."""
    ctas = (n + 31) // 32
    return max(1, min(k // 512 if k >= 512 else 1, (240 + ctas - 1) // ctas))


def ref_partials(x, w, scales, split):
    """[split, M, N] float32 partials (lane 0 of the butterfly)."""
    x = np.asarray(x, np.float16).astype(F32)
    m, k = x.shape
    n = w.shape[0]
    wv = e4m3_decode(np.asarray(w, np.uint8))  # [N, K]
    sc = ue8m0_scale(np.asarray(scales, np.uint8))  # [N/32, K/32]
    ks = ksplit_of(k, split)
    out = np.zeros((split, m, n), F32)
    for s in range(split):
        kbeg, kend = s * ks, min(k, s * ks + ks)
        acc = np.zeros((32, m, n), F32)
        for lane in range(32):
            k0 = kbeg + lane * 16
            while k0 < kend:
                dot = np.zeros((m, n), F32)
                for i in range(16):
                    dot = fmaf(wv[None, :, k0 + i], x[:, None, k0 + i], dot)
                scale = sc[np.arange(n) // 32, k0 // 32][None, :]
                acc[lane] = fmaf(dot, scale, acc[lane])
                k0 += 512
        idx = np.arange(32)
        for o in (16, 8, 4, 2, 1):
            acc = (acc + acc[idx ^ o]).astype(F32)
        out[s] = acc[0]
    return out


def ref_gemv(x, w, scales, split, bias=None):
    parts = ref_partials(x, w, scales, split)
    if split == 1 and bias is None:
        return parts[0].astype(np.float16)
    v = np.zeros(parts.shape[1:], F32)
    for s in range(split):
        v = (v + parts[s]).astype(F32)
    if bias is not None:
        v = (v + np.asarray(bias, np.float16).astype(F32)[None, :]).astype(F32)
    return v.astype(np.float16)
