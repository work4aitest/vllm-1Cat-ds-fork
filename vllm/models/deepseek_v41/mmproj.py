# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the V4.1 vision tower and its routing bias from checkpoint sidecars.

The GGUF text route carries no ``vision.*`` tensors in its shards: the tower
ships as a separate mmproj file (298 tensors, ``projector_type=deepseek41v``).
This maps those names onto :class:`V41VisionTower`, which keeps the
checkpoint's ``vision.*`` / ``aligner.*`` naming.

Layout was measured against the shipped file, not assumed: mmproj stores every
weight as ``[out, in]``, like ``nn.Linear``, so no tensor is transposed here.
``v.patch_embd.weight`` is ``[1024, 3, 14, 14]`` and only needs flattening to
``[1024, 588]``. The one real merge is ``_MLP.w1``: mmproj keeps ``ffn_gate``
and ``ffn_up`` apart, while the tower fuses them into ``[2 * inter_dim, dim]``
and chunks at forward (gate first).

``ffn.gate.bias_vl`` is also absent from the shards and is side-loaded from the
checkpoint's ``bias_vl_layers_0_39.npy``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_GLOBAL: dict[str, str] = {
    "v.patch_embd.weight": "vision.patch_embed.proj.weight",
    "v.patch_embd.bias": "vision.patch_embed.proj.bias",
    "v.post_ln.weight": "vision.norm.weight",
    "mm.1.weight": "aligner.w1.weight",
    "mm.1.bias": "aligner.w1.bias",
    "mm.2.weight": "aligner.w2.weight",
    "mm.2.bias": "aligner.w2.bias",
    "v.token_embd.img_start": "image_start",
    "v.token_embd.img_end": "image_end",
    "v.image_newline": "image_newline",
}
_BLOCK: dict[str, str] = {
    "attn_qkv.weight": "attn.wqkv.weight",
    "attn_qkv.bias": "attn.wqkv.bias",
    "attn_out.weight": "attn.wo.weight",
    "attn_out.bias": "attn.wo.bias",
    "ffn_down.weight": "mlp.w2.weight",
    "ln1.weight": "norm1.weight",
    "ln2.weight": "norm2.weight",
}
# The fused pair: mmproj suffix -> row half of _MLP.w1 ("gate" comes first).
_FUSED = {
    "ffn_gate.weight": ("mlp.w1.weight", "gate"),
    "ffn_up.weight": ("mlp.w1.weight", "up"),
}


def _read_mmproj_tensors(path: str) -> dict[str, torch.Tensor]:
    import gguf

    reader = gguf.GGUFReader(path)
    out: dict[str, torch.Tensor] = {}
    for tensor in reader.tensors:
        value = torch.from_numpy(tensor.data.copy())
        if tensor.tensor_type.name == "BF16":
            # numpy has no bfloat16: GGUF hands over the raw uint16 words.
            value = value.view(torch.bfloat16)
        out[tensor.name] = value
    return out


def load_mmproj_into_tower(tower: torch.nn.Module, mmproj_path: str | Path) -> int:
    """Copy every mmproj tensor into ``tower``; returns how many were consumed.

    Raises when a tensor the tower owns is absent, or a shape disagrees: the
    tower allocates with ``torch.empty``, so a silently skipped tensor would
    feed uninitialised memory into the forward pass.
    """
    raw = _read_mmproj_tensors(str(mmproj_path))
    params = dict(tower.named_parameters())
    staged: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    def stage(src: str, dst: str, value: torch.Tensor) -> None:
        target = params.get(dst)
        if target is None:
            raise KeyError(f"{src}: the tower has no parameter {dst}")
        if src == "v.patch_embd.weight":
            # [1024, 3, 14, 14] -> [1024, 588].
            value = value.reshape(value.shape[0], -1)
        value = value.to(target.dtype)
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(
                f"{src}: shape {tuple(value.shape)} != {dst} {tuple(target.shape)}"
            )
        staged[dst] = value
        used.add(src)

    for src, dst in _GLOBAL.items():
        value = raw.get(src)
        if value is None:
            raise KeyError(f"mmproj has no {src}")
        stage(src, dst, value)

    for src, value in raw.items():
        if not src.startswith("v.blk."):
            continue
        _, _, index, rest = src.split(".", 3)
        fused_entry = _FUSED.get(rest)
        if fused_entry is not None:
            dst_suffix, half = fused_entry
            dst = f"vision.blocks.{index}.{dst_suffix}"
            target = params[dst]
            rows = staged.get(dst)
            if rows is None:
                rows = torch.zeros(target.shape, dtype=target.dtype)
                staged[dst] = rows
            if rows.shape[0] != 2 * value.shape[0]:
                raise ValueError(
                    f"{src}: {value.shape[0]} rows does not match the "
                    f"{rows.shape[0]}-row fused w1"
                )
            offset = 0 if half == "gate" else value.shape[0]
            value = value.to(target.dtype)
            if tuple(value.shape[1:]) != tuple(target.shape[1:]):
                raise ValueError(
                    f"{src}: shape {tuple(value.shape)} != {dst} {tuple(target.shape)}"
                )
            rows[offset : offset + value.shape[0]] = value
            used.add(src)
            continue
        dst_suffix = _BLOCK.get(rest)
        if dst_suffix is None:
            raise KeyError(f"mmproj tensor {src} has no mapping")
        stage(src, f"vision.blocks.{index}.{dst_suffix}", value)

    missing = [name for name in params if name not in staged]
    if missing:
        raise ValueError(
            f"mmproj {Path(mmproj_path).name} left {len(missing)} tower tensors "
            f"unset: {missing[:4]}"
        )
    with torch.no_grad():
        for name, value in staged.items():
            params[name].copy_(value)
    logger.info(
        "V4.1 vision: loaded %d tensors from %s", len(used), Path(mmproj_path).name
    )
    return len(used)


def _layer_index(module_name: str) -> int | None:
    """The checkpoint layer id of a ``...layers.<i>....`` module name.

    ``DeepseekV41Model.layers`` is indexed by checkpoint layer id (the layers
    of the other pipeline stage are PPMissingLayer placeholders), so the name
    segment is the id.
    """
    parts = module_name.split(".")
    for previous, current in zip(parts, parts[1:]):
        if previous == "layers":
            return int(current) if current.isdigit() else None
    return None


def load_bias_vl(model: torch.nn.Module, bias_vl_path: str | Path) -> int:
    """Attach the per-layer VL routing bias to every target MoE gate.

    The GGUF shards carry no ``ffn.gate.bias_vl`` tensor, so it is side-loaded
    from ``bias_vl_layers_0_39.npy`` (``[n_layers, n_experts]``, float32). All
    384 experts get a non-zero bias (layer means 10.7 -> 32.2, within-layer std
    0.02-0.19), so a constant cannot stand in for it.

    The drafter's MoE is deliberately skipped: it keeps ``bias_vl = None``
    because the reference MTP never routes image rows.
    """
    import numpy as np

    array = np.load(str(bias_vl_path))
    if array.ndim != 2:
        raise ValueError(
            f"{bias_vl_path}: expected [layers, experts], got {array.shape}"
        )
    layers, experts = array.shape
    loaded = 0
    for name, module in model.named_modules():
        gate = getattr(module, "gate", None)
        if gate is None or not hasattr(gate, "bias_vl"):
            continue
        index = _layer_index(name)
        if index is None or not 0 <= index < layers:
            continue
        if gate.bias_vl is not None:
            continue
        if gate.bias.shape[0] != experts:
            raise ValueError(
                f"{name}: gate has {gate.bias.shape[0]} experts, bias_vl {experts}"
            )
        # Follow the gate: load_bias_vl runs after the weights are placed, so
        # the parameter must be created on their device, not on the CPU that
        # torch.from_numpy defaults to.
        bias = torch.from_numpy(array[index].astype("float32").copy()).to(
            device=gate.bias.device, dtype=gate.bias.dtype
        )
        gate.bias_vl = torch.nn.Parameter(bias, requires_grad=False)
        loaded += 1
    if loaded == 0:
        raise ValueError(f"{bias_vl_path}: no MoE gate accepted a bias_vl")
    logger.info("V4.1 vision: attached bias_vl to %d gates", loaded)
    return loaded
