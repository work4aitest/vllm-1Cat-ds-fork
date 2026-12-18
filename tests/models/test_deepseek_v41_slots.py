# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_SEQ: the model's per-slot state (deepseek_v41/slots.py).

CPU only. The module tree is a stand-in with the real state classes' buffer
names (checked against their sources below); the packed KV store is the real
``V41PackedKV`` with a one-rank group and a host-memory shim for the CUDA
registration, so ``v41_add_slot`` itself runs.
"""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.kernels.deepseek_v41_compression import V41C2State
from vllm.model_executor.layers import deepseek_v41_engram
from vllm.model_executor.layers.quantization import gguf_expert_cache
from vllm.models.deepseek_v41 import kv_store, slots
from vllm.models.deepseek_v41 import model as v41_model
from vllm.models.deepseek_v41.kv_pack import C_ROW, I_ROW
from vllm.models.deepseek_v41.pp_commit import StageCommit
from vllm.models.deepseek_v41.slots import V41Slots

GROUP = SimpleNamespace(
    rank_in_group=0, world_size=1, broadcast_object=lambda obj, src: obj
)
SOURCES = {0: 4, 3: 128}


class Native:
    def __init__(self):
        self.registered = []

    def host_register(self, pointer, size):
        self.registered.append((pointer, size))

    def mapped_view(self, host, device_index):
        return host


@pytest.fixture
def native(monkeypatch):
    shim = Native()
    monkeypatch.setattr(gguf_expert_cache, "_native", lambda: shim)
    return shim


def _store(max_len=256):
    return kv_store.V41PackedKV(SOURCES, max_len, torch.device("cpu"), GROUP)


def _buffers(module, values):
    for name, value in values.items():
        module.register_buffer(name, value, persistent=False)
    return module


class Ring(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4))  # shared
        self.register_buffer("window_ring", torch.zeros(8, 4), persistent=False)


def _c2():
    state = V41C2State.__new__(V41C2State)
    nn.Module.__init__(state)
    return _buffers(
        state,
        {
            "norm_weight": torch.ones(512),  # shared
            "partial": torch.zeros(2, 512),
            "candidates": torch.zeros(7, 2, 512),
            "metadata": torch.zeros(3, dtype=torch.int64),
            "position": torch.zeros(1, dtype=torch.int64),
        },
    )


def _hash():
    state = deepseek_v41_engram.V41EngramHashState.__new__(
        deepseek_v41_engram.V41EngramHashState
    )
    nn.Module.__init__(state)
    return _buffers(
        state,
        {
            "token_map": torch.arange(16),  # shared
            "history": torch.tensor([-1, -1, -1, 0]),
            "candidates": torch.zeros(5, 3, dtype=torch.int64),
            "metadata": torch.zeros(3, dtype=torch.int64),
        },
    )


class Model(nn.Module):
    """The attributes V41Slots reads, laid out like DeepseekV41Model."""

    v41_slots = None
    v41_init_slots = v41_model.DeepseekV41Model.v41_init_slots
    v41_bind_slot = v41_model.DeepseekV41Model.v41_bind_slot

    def __init__(self, store, first_stage=True, pipelined=True):
        super().__init__()
        self.rings = nn.ModuleList([Ring(), Ring()])
        self.compressors = nn.ModuleList([_c2(), _c2(), _c2()])
        self.hash_state = _hash() if first_stage else None
        _buffers(
            self,
            {
                "pending_length": torch.zeros(1, dtype=torch.int64),
                "pending_position": torch.zeros(1, dtype=torch.int64),
                "pending_prefill": torch.ones(1, dtype=torch.bool),
                "stage_commit_count": torch.zeros(1, dtype=torch.int64),  # shared
            },
        )
        self.stage_commit = StageCommit() if first_stage and pipelined else None
        self.start_layer = 0
        shared = SimpleNamespace(store=store)
        self.layers = [SimpleNamespace(attn=SimpleNamespace(shared=shared))]


def _per_slot(model):
    """Every per-slot object, read the way the model's code reads it."""
    store = model.layers[0].attn.shared.store
    out = {}
    for i, ring in enumerate(model.rings):
        out[f"ring{i}"] = ring.window_ring
    for i, state in enumerate(model.compressors):
        for name in slots._C2_FIELDS:
            out[f"c2{i}.{name}"] = getattr(state, name)
    if model.hash_state is not None:
        for name in slots._HASH_FIELDS:
            out[f"hash.{name}"] = getattr(model.hash_state, name)
    for name in slots._PENDING_FIELDS:
        out[name] = getattr(model, name)
    if model.stage_commit is not None:
        out["stage_commit"] = model.stage_commit
    if store is not None:
        out["arena"] = store.arena
        out["host_cpu"] = store.host_cpu
        out["mapped"] = store.mapped
        for table in ("host", "hot", "index"):
            for source, tensor in getattr(store, table).items():
                out[f"{table}{source}"] = tensor
    return out


def _shared(model):
    store = model.layers[0].attn.shared.store
    out = {
        "ring.weight": model.rings[0].weight,
        "norm_weight": model.compressors[0].norm_weight,
        "stage_commit_count": model.stage_commit_count,
    }
    if model.hash_state is not None:
        out["token_map"] = model.hash_state.token_map
    if store is not None:
        out["staging"] = store.staging
        out["selected"] = store.selected
        out["native"] = store.native
    return out


def _fill(state, value):
    for key, item in state.items():
        if isinstance(item, torch.Tensor):
            item.fill_(value if item.dtype != torch.bool else bool(value % 2))
        elif isinstance(item, StageCommit):
            item.after_forward(["r"], [5], [3])  # arm a decode forward


def test_slots_hold_independent_state(native):
    model = Model(_store())
    first = _per_slot(model)
    initial = {k: v.clone() for k, v in first.items() if isinstance(v, torch.Tensor)}
    shared = _shared(model)
    table = V41Slots(model, 3, GROUP)
    assert table.current == 0 and table.store_slots == 3
    assert all(_per_slot(model)[k] is v for k, v in first.items())

    seen = [first]
    for slot in (1, 2):
        table.bind(slot)
        state = _per_slot(model)
        assert state.keys() == first.keys()
        for key, value in state.items():
            for other in seen:
                assert value is not other[key], key
                if isinstance(value, torch.Tensor) and value.numel():
                    assert value.data_ptr() != other[key].data_ptr(), key
            if key in initial:
                # A new slot starts from the constructors' values.
                assert torch.equal(value, initial[key]), key
        assert isinstance(state["stage_commit"], StageCommit)
        assert not state["stage_commit"].armed
        assert all(_shared(model)[k] is v for k, v in shared.items())
        seen.append(state)

    # Writes through the bound slot stay in it.
    for slot in range(3):
        table.bind(slot)
        _fill(_per_slot(model), 10 + slot)
    for slot in (2, 0, 1, 1, 0):
        table.bind(slot)
        assert table.current == slot
        for key, value in _per_slot(model).items():
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bool:
                    expected = bool((10 + slot) % 2)
                    assert bool(value.all()) == expected, (slot, key)
                else:
                    assert bool((value == 10 + slot).all()), (slot, key)
            elif isinstance(value, StageCommit):
                assert value.armed
            else:
                assert value is seen[slot][key], (slot, key)
    assert all(_shared(model)[k] is v for k, v in shared.items())


def test_store_slot_rows(native):
    store = _store()
    model = Model(store)
    assert native.registered == [(store.host_cpu.data_ptr(), store.host_cpu.numel())]
    table = V41Slots(model, 2, GROUP)
    assert len(native.registered) == 2
    table.bind(1)
    pointer, size = native.registered[1]
    assert (pointer, size) == (store.host_cpu.data_ptr(), store.host_cpu.numel())
    assert set(store.host) == set(store.hot) == set(store.index) == set(SOURCES)
    for source in SOURCES:
        rows = store.rows[source]
        assert store.host[source].shape == (rows, C_ROW)
        assert store.hot[source].shape == (store.hot_rows[source], C_ROW)
        assert store.index[source].shape == (rows, I_ROW)
        # The slot's host rows are views of its own arena, at the source's offset.
        start = store.host_cpu.data_ptr() + store.offsets[source]
        assert store.host[source].data_ptr() == start
    store.host[3][-1].fill_(9)
    table.bind(0)
    assert not bool(store.host_cpu.any())
    table.bind(1)
    assert int(store.host_cpu.sum()) == 9 * C_ROW


def test_hot_refill_uses_the_bound_slot(native):
    """1Cat #1341: refill_hot after a session hit rewrites the bound slot's hot
    ring from that slot's own host arena and leaves every other slot alone."""
    store = _store(40960)
    table = V41Slots(Model(store), 2, GROUP)
    for slot in (0, 1):
        table.bind(slot)
        for source in SOURCES:
            host = store.host[source]
            rows = torch.arange(host.shape[0]).unsqueeze(1) * (slot + 1)
            host.copy_((rows + torch.arange(C_ROW)) % 251)
            store.hot[source].fill_(0xEE)
    table.bind(1)
    cached = 40000  # past the hot ring of both sources
    assert store.refill_hot(cached) > 0
    for source, ratio in SOURCES.items():
        size, hi = store.hot_rows[source], cached // ratio - 1
        rows = torch.arange(max(0, hi - size + 1), hi + 1)
        assert torch.equal(store.hot[source][rows % size], store.host[source][rows])
    table.bind(0)
    for source in SOURCES:
        assert bool((store.hot[source] == 0xEE).all()), source


def test_counts_and_bytes(native):
    model = Model(_store())
    table = V41Slots(model, 4, GROUP)
    assert table.counts == {"ring": 2, "c2": 3, "hash": 1, "pending": 3, "commit": 1}
    state = _per_slot(model)
    tensors = [
        v
        for k, v in state.items()
        if isinstance(v, torch.Tensor) and not k.startswith(("host", "mapped", "arena"))
    ]
    per_slot = sum(t.numel() * t.element_size() for t in tensors)
    assert table.device_bytes == 3 * per_slot
    assert table.host_bytes == 3 * state["host_cpu"].numel()


def test_later_stage_and_single_slot(native):
    model = Model(None, first_stage=False)
    table = V41Slots(model, 2, GROUP)
    assert table.counts["hash"] == table.counts["commit"] == 0
    assert table.store_slots == 0 and not native.registered
    ring = model.rings[0].window_ring
    table.bind(1)
    assert model.rings[0].window_ring is not ring and model.stage_commit is None
    one = V41Slots(Model(None), 1, GROUP)
    one.bind(0)
    assert one.device_bytes == one.host_bytes == 0


@pytest.mark.parametrize("num_slots", [0, 5])
def test_slot_count_fails_closed(num_slots):
    with pytest.raises(ValueError, match="supported 1..4"):
        V41Slots(Model(None), num_slots, GROUP)


@pytest.mark.parametrize("slot", [-1, 2, 4])
def test_bind_outside_range_fails_closed(slot):
    table = V41Slots(Model(None), 2, GROUP)
    with pytest.raises(ValueError, match="outside 0..1"):
        table.bind(slot)
    assert table.current == 0


def test_model_bind_resets_only_a_new_sequence(monkeypatch, native):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: GROUP)
    model = Model(_store())
    model.v41_init_slots(3)
    assert isinstance(model.v41_slots, V41Slots)
    assert model.v41_slots.num_slots == 3
    commits = []
    for slot in range(3):
        model.v41_bind_slot(slot, new_sequence=False)
        model.stage_commit.after_forward([f"r{slot}"], [5], [3])
        commits.append(model.stage_commit)
    assert len({id(c) for c in commits}) == 3
    model.v41_bind_slot(1, new_sequence=False)
    assert model.stage_commit is commits[1] and commits[1].armed
    model.v41_bind_slot(1, new_sequence=True)  # a new request in slot 1
    assert not commits[1].armed
    assert commits[0].armed and commits[2].armed
    model.v41_bind_slot(2, new_sequence=True)
    assert not commits[2].armed and commits[0].armed


def test_model_bind_without_commit(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: GROUP)
    model = Model(None, pipelined=False)
    model.v41_init_slots(2)
    model.v41_bind_slot(1, new_sequence=True)
    assert model.v41_slots.current == 1


def _registered_buffers(cls):
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "register_buffer"
        and isinstance(node.args[0], ast.Constant)
    }


def test_stand_in_matches_the_real_state_classes():
    """The fields slots.py swaps are registered buffers of the real classes."""
    assert set(slots._C2_FIELDS) <= _registered_buffers(V41C2State)
    assert set(slots._HASH_FIELDS) <= _registered_buffers(
        deepseek_v41_engram.V41EngramHashState
    )
    model_buffers = _registered_buffers(v41_model.DeepseekV41Model)
    assert set(slots._PENDING_FIELDS) <= model_buffers
    assert "stage_commit_count" in model_buffers  # shared, not swapped
    attention = [
        cls
        for cls in vars(v41_model).values()
        if inspect.isclass(cls)
        and cls.__module__ == v41_model.__name__
        and "window_ring" in _registered_buffers(cls)
    ]
    assert attention, "no V4.1 module registers window_ring"
    source = inspect.getsource(kv_store.V41PackedKV.__init__)
    for name in kv_store.V41PackedKV.V41_SLOT_FIELDS:
        assert f"self.{name} = " in source, name
