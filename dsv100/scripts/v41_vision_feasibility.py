#!/usr/bin/env python3
"""Prove-or-disprove: can the mmproj tower weights drive upstream V41VisionTower?

Loads the real mmproj GGUF, maps its 264 tensors onto the upstream tower's
parameter names using the documented table, then runs one synthetic image
through the full path (patch embed -> 32 ViT blocks -> 3x3 aligner -> span).

This is a FEASIBILITY PROOF, not the loader we would ship: it does the mapping
with an explicit name table so a mismatch fails loudly instead of silently
leaving a parameter at its random init.
"""
import math
import sys

import numpy as np
import torch

# Our tree predates #1561, so envs.VLLM_V41_VISION does not exist yet. That
# single missing symbol is the entire envs.py gap; stub it to import the tower.
import vllm.envs as _envs
if not hasattr(_envs, "VLLM_V41_VISION"):
    _envs.VLLM_V41_VISION = "1"

sys.path.insert(0, "/tmp")
from upstream_vision import V41VisionGeometry, V41VisionTower  # noqa: E402

MMPROJ = "/opt/dsv100-models/gguf/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf"

import gguf  # noqa: E402


def _bf16_to_f32(raw: np.ndarray, n: int) -> np.ndarray:
    """BF16 is the high 16 bits of an FP32 with the same exponent."""
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)[: n * 2]
    u16 = b.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def read_mmproj(path):
    """Return {name: float32 ndarray} in the checkpoint's own (GGUF) layout.

    gguf hands back BF16/F16 as raw uint8, so decode by element count derived
    from t.shape rather than trusting the returned array's shape.
    """
    r = gguf.GGUFReader(path)
    out, skipped = {}, []
    for t in r.tensors:
        n = int(np.prod(t.shape))
        shape = tuple(int(d) for d in t.shape)
        tn = t.tensor_type.name
        raw = np.asarray(t.data)
        if tn == "F32":
            out[t.name] = raw.reshape(shape).astype(np.float32, copy=False)
        elif tn == "BF16":
            out[t.name] = _bf16_to_f32(raw, n).reshape(shape)
        elif tn == "F16":
            b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)[: n * 2]
            out[t.name] = b.view(np.float16).astype(np.float32).reshape(shape)
        else:
            skipped.append((t.name, tn))
    if skipped:
        print(f"  (skipped {len(skipped)} non-float tensors: {skipped[:3]})")
    return out


def load_state(tower, tensors):
    """Map mmproj names onto tower parameters. Returns (loaded, missing)."""
    sd = {}
    g = tower.geometry

    # GGUF: [kh, kw, c, out]. The tower flattens pixels as (c, kh, kw), so the
    # input axis must be reordered before the Linear weight becomes [out, 3pp].
    pw = tensors["v.patch_embd.weight"].reshape(g.patch_size, g.patch_size, 3, g.dim)
    sd["vision.patch_embed.proj.weight"] = torch.from_numpy(
        np.ascontiguousarray(pw).transpose(3, 2, 0, 1).reshape(g.dim, 3 * g.patch_size ** 2)
    ).float()
    sd["vision.patch_embed.proj.bias"] = torch.from_numpy(tensors["v.patch_embd.bias"]).float()
    sd["vision.norm.weight"] = torch.from_numpy(tensors["v.post_ln.weight"]).float()

    for i in range(g.n_layers):
        p = f"v.blk.{i}."
        q = f"vision.blocks.{i}."
        sd[q + "attn.wqkv.weight"] = torch.from_numpy(tensors[p + "attn_qkv.weight"]).float().T
        sd[q + "attn.wqkv.bias"] = torch.from_numpy(tensors[p + "attn_qkv.bias"]).float()
        sd[q + "attn.wo.weight"] = torch.from_numpy(tensors[p + "attn_out.weight"]).float().T
        sd[q + "attn.wo.bias"] = torch.from_numpy(tensors[p + "attn_out.bias"]).float()
        # _MLP.w1 is fused: chunk(2) yields (gate, up) -> gate first.
        gate = torch.from_numpy(tensors[p + "ffn_gate.weight"]).float()
        up = torch.from_numpy(tensors[p + "ffn_up.weight"]).float()
        # GGUF matrices are [in, out]; _MLP.w1 is [in, 2*inter] with gate first.
        sd[q + "mlp.w1.weight"] = torch.cat([gate, up], dim=1).T
        sd[q + "mlp.w2.weight"] = torch.from_numpy(tensors[p + "ffn_down.weight"]).float().T
        sd[q + "norm1.weight"] = torch.from_numpy(tensors[p + "ln1.weight"]).float()
        sd[q + "norm2.weight"] = torch.from_numpy(tensors[p + "ln2.weight"]).float()

    sd["aligner.w1.weight"] = torch.from_numpy(tensors["mm.1.weight"]).float().T
    sd["aligner.w1.bias"] = torch.from_numpy(tensors["mm.1.bias"]).float()
    sd["aligner.w2.weight"] = torch.from_numpy(tensors["mm.2.weight"]).float().T
    sd["aligner.w2.bias"] = torch.from_numpy(tensors["mm.2.bias"]).float()
    sd["image_start"] = torch.from_numpy(tensors["v.token_embd.img_start"]).float()
    sd["image_end"] = torch.from_numpy(tensors["v.token_embd.img_end"]).float()
    sd["image_newline"] = torch.from_numpy(tensors["v.image_newline"]).float()
    return sd


def main():
    tensors = read_mmproj(MMPROJ)
    print(f"mmproj tensors: {len(tensors)}")

    cfg = {
        "hidden_size": 1024, "num_hidden_layers": 32, "num_attention_heads": 16,
        "intermediate_size": 2816, "patch_size": 14, "downsample_ratio": 3,
        "rope_theta": 10000.0, "image_size": 672,
    }
    hidden_size = 5120
    tower = V41VisionTower(cfg, hidden_size, dtype=torch.float32)

    sd = load_state(tower, tensors)
    own = dict(tower.named_parameters())
    missing = [k for k in own if k not in sd]
    extra = [k for k in sd if k not in own]
    print(f"tower params {len(own)} | mapped {len(sd)} | MISSING {len(missing)} | EXTRA {len(extra)}")
    if missing:
        print("  missing sample:", missing[:6])
    if extra:
        print("  extra sample:", extra[:6])

    bad_shape = []
    for k, v in sd.items():
        if k in own and tuple(v.shape) != tuple(own[k].shape):
            bad_shape.append((k, tuple(v.shape), tuple(own[k].shape)))
    print(f"shape mismatches: {len(bad_shape)}")
    for b in bad_shape[:8]:
        print("   ", b)

    if missing or bad_shape:
        print("RESULT: FAIL (mapping incomplete)")
        return 1

    tower.load_state_dict(sd, strict=True)
    tower.eval()
    print("RESULT: load_state_dict(strict=True) PASSED")

    # One synthetic image through the real path.
    g = tower.geometry
    n_vit_h = n_vit_w = 24          # 24*14 = 336 px, /3 -> 8x8 = 64 llm tokens
    # span() takes [num_patches, 3*patch*patch], exactly like image_patches().
    patches = torch.randn(n_vit_h * n_vit_w, 3 * g.patch_size ** 2)
    with torch.inference_mode():
        span = tower.span(patches, n_vit_h, n_vit_w)
    n_llm = math.ceil(n_vit_h / g.downsample_ratio) * math.ceil(n_vit_w / g.downsample_ratio)
    # Upstream: num_image_tokens(h, w) = h * (w + 1) + 2 -- each row carries a
    # learned image_newline, plus the image_start/image_end delimiters.
    n_llm_h = math.ceil(n_vit_h / g.downsample_ratio)
    n_llm_w = math.ceil(n_vit_w / g.downsample_ratio)
    expected = (n_llm_h * (n_llm_w + 1) + 2, hidden_size)
    print(f"span shape {tuple(span.shape)}  expected {expected}")
    print(f"span finite: {bool(torch.isfinite(span).all())}  "
          f"absmean {span.abs().mean().item():.4f}")
    ok = tuple(span.shape) == expected and bool(torch.isfinite(span).all())
    print("RESULT:", "PASS — forward produced a finite span" if ok else "FAIL — bad span")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
