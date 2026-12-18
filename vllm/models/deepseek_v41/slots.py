# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_SEQ: the V4.1 model's per-sequence device state, per slot.

Everything below continues one sequence from step to step, so each running
request needs its own copy (vllm/v1/core/sched/v41_multi_seq.py):

- the window rings of the ring layers and compressed anchors (attention);
- the ratio-2 compressor states (incomplete pair, candidates, metadata);
- the Engram hash history (first stage);
- the pending commit buffers (the forward's length, position, prefill flag);
- the first stage's commit protocol (``StageCommit``, PP only);
- the packed long-context KV rows (host arena, hot ring, GPU index keys).

The rest is shared: weights, per-step scratch (the store's staging and
selected-row buffers, the index-reduce bank, ``stage_commit_count``, the
shared attention metadata), Engram IO and everything the vLLM block pool owns
per request (paged window and draft caches).

Binding swaps the module dictionary entries that hold these tensors
(``_buffers``, ``__dict__``); it costs a few microseconds of host time and
runs only when the step's slot differs from the bound one. Eager code then
reads the bound slot; CUDA graphs bake pointers, so each slot replays graphs
captured while it was bound (the runner keys them by slot).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger

from .pp_commit import StageCommit

if TYPE_CHECKING:
    from .model import DeepseekV41Model

logger = init_logger(__name__)

_C2_FIELDS = ("partial", "candidates", "metadata", "position")
_HASH_FIELDS = ("history", "candidates", "metadata")
_PENDING_FIELDS = ("pending_length", "pending_position", "pending_prefill")


def _fresh(tensor: torch.Tensor) -> torch.Tensor:
    # Created right after load, before any forward: slot 0 holds the
    # constructors' initial values, which every new slot starts from.
    return tensor.detach().clone()


class V41Slots:
    def __init__(self, model: DeepseekV41Model, num_slots: int, group: Any):
        from vllm.model_executor.kernels.deepseek_v41_compression import V41C2State

        if not 1 <= num_slots <= 4:
            raise ValueError(f"V4.1 slots: {num_slots} (supported 1..4)")
        self.num_slots = num_slots
        self.current = 0
        # (namespace dict, key, the value of every slot); bind() writes
        # namespace[key] = values[slot].
        self._entries: list[tuple[dict, str, list[Any]]] = []
        self.device_bytes = 0
        self.host_bytes = 0
        counts = {"ring": 0, "c2": 0, "hash": 0, "pending": 0, "commit": 0}

        def add(namespace: dict, key: str, make) -> None:
            first = namespace[key]
            values = [first] + [make(first) for _ in range(num_slots - 1)]
            for value in values[1:]:
                if isinstance(value, torch.Tensor):
                    self.device_bytes += value.numel() * value.element_size()
            self._entries.append((namespace, key, values))

        for module in model.modules():
            if "window_ring" in module._buffers:
                add(module._buffers, "window_ring", _fresh)
                counts["ring"] += 1
            if isinstance(module, V41C2State):
                for name in _C2_FIELDS:
                    add(module._buffers, name, _fresh)
                counts["c2"] += 1
        hash_state = model.hash_state
        if hash_state is not None:
            for name in _HASH_FIELDS:
                add(hash_state._buffers, name, _fresh)
            counts["hash"] = 1
        for name in _PENDING_FIELDS:
            add(model._buffers, name, _fresh)
        counts["pending"] = len(_PENDING_FIELDS)
        if model.__dict__.get("stage_commit") is not None:
            add(model.__dict__, "stage_commit", lambda _: StageCommit())
            counts["commit"] = 1
        store = model.layers[model.start_layer].attn.shared.store
        self.store_slots = 0
        if store is not None:
            states = [store.v41_slot_state()] + [
                store.v41_add_slot(group) for _ in range(num_slots - 1)
            ]
            for name in store.V41_SLOT_FIELDS:
                self._entries.append((store.__dict__, name, [s[name] for s in states]))
            for state in states[1:]:
                self.host_bytes += state["host_cpu"].numel()
                for table in ("hot", "index"):
                    self.device_bytes += sum(t.numel() for t in state[table].values())
            self.store_slots = num_slots
        self.counts = counts
        logger.info(
            "V4.1 slots (VLLM_V41_MULTI_SEQ): %d slots; per slot %d window "
            "rings, %d C2 states, hash state %s, pending buffers, stage "
            "commit %s, packed KV %s; extra GPU %.1f MiB, extra host %.0f MiB",
            num_slots,
            counts["ring"],
            counts["c2"],
            "yes" if counts["hash"] else "no",
            "yes" if counts["commit"] else "no",
            "yes" if store is not None else "no",
            self.device_bytes / 2**20,
            self.host_bytes / 2**20,
        )

    def bind(self, slot: int) -> None:
        if slot == self.current:
            return
        if not 0 <= slot < self.num_slots:
            raise ValueError(f"V4.1 slots: slot {slot} outside 0..{self.num_slots - 1}")
        for namespace, key, values in self._entries:
            namespace[key] = values[slot]
        self.current = slot
