# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 small-kernel fusions against today's kernels (CPU, Triton interpreter).

* VLLM_V41_FUSE_TRANSITION: ``_transition_fused3`` (one launch, one ticket
  per CTA, last-arrival finish) must give ``_transition_parts3`` +
  ``_transition_finish3``'s residual, FP16 collapse and mixes bit for bit, for
  1..6 tokens (7..8 take the old kernels), MIX on/off, every fn-row grouping
  and every timing variant (early row loads, NORM block pairs, quadrant
  Sinkhorn), and must leave its counters at zero.
* VLLM_V41_FUSE_ATTN_PREP: ``_attn_prep`` must give ``_rotate`` (query) and
  ``_short_rms`` -> ``_rotate`` -> ``_qdq`` (window) bit for bit.
* VLLM_V41_FUSE_ATTN_POST: ``_attn_post`` must give ``_ring_insert`` ->
  ``_rotate`` (inverse) -> ``_qdq`` bit for bit, ring included.

Scope: the interpreter runs programs one after another and ``tl.sum`` as a
numpy reduction, so these tests prove the kernels' logic (ticket counting,
who finishes, re-arming, chunk order, residual write-after-read), not the
GPU's reduction trees or memory ordering. For the transition tests the
interpreter's 4- and 2-element sums are replaced by the order the sm_70 code
uses (4 lanes: xor-2 pairs first, ``(x0 + x2) + (x1 + x3)``), so the old
Sinkhorn and the quadrant one are compared under the GPU's summation order.
Reduction layouts are compared on sm_70 TTGIR in
test_deepseek_v41_small_fuse_sm70.py; the GPU check is
benchmarks/deepseek_v41/small_fuse_check.py.

    python tests/models/test_deepseek_v41_small_fuse.py   # or pytest
"""

import os

os.environ["TRITON_INTERPRET"] = "1"  # before triton is imported

import importlib  # noqa: E402
import importlib.util  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.runtime import interpreter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

_ENV = {
    "VLLM_V41_HC_WINDOW": "2048",
    "VLLM_V41_HC_COLS": "32",
    "VLLM_V41_HC_PW": "4",
    "VLLM_V41_HC_FW": "4",
    "VLLM_V41_HC_V3": "1",
    "VLLM_V41_HC_V3_GROUPS": "8",
}


class _Envs(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("VLLM_"):
            return _ENV.get(name, "0")
        raise AttributeError(name)


def _stubs():
    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    if "vllm.triton_utils" not in sys.modules:
        tu = types.ModuleType("vllm.triton_utils")
        tu.tl, tu.triton = tl, triton
        sys.modules["vllm.triton_utils"] = tu
    if "vllm.logger" not in sys.modules:
        lg = types.ModuleType("vllm.logger")
        lg.init_logger = logging.getLogger
        sys.modules["vllm.logger"] = lg
    if "vllm.envs" not in sys.modules:
        envs = _Envs("vllm.envs")
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs


def _load(name, rel):
    _stubs()
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FUSED = _load(
    "v41_small_fuse_mhc", "vllm/model_executor/kernels/mhc/deepseek_v41_fused.py"
)


def _package(name, path=None):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(ROOT / path)] if path else []
        sys.modules[name] = mod
    return sys.modules[name]


def _load_attention():
    # The model package's __init__ pulls in the whole model; load just the
    # kernel modules, with the prefill BMM (unused here) stubbed out.
    _package("vllm.models", "vllm/models")
    _package("vllm.models.deepseek_v4", "vllm/models/deepseek_v4")
    _package("vllm.models.deepseek_v4.common", "vllm/models/deepseek_v4/common")
    _package("vllm.models.deepseek_v4.common.ops", "vllm/models/deepseek_v4/common/ops")
    bmm = types.ModuleType("vllm.models.deepseek_v4.common.ops.sparse_prefill_bmm")
    bmm.attend_gathered_keys = None
    sys.modules.setdefault(bmm.__name__, bmm)
    _package("vllm.models.deepseek_v41", "vllm/models/deepseek_v41")
    return tuple(
        importlib.import_module("vllm.models.deepseek_v41." + name)
        for name in ("attn_fuse", "quant_rope", "norm", "attention_ops")
    )


ATTN, ROPE, NORM, OPS = _load_attention()


@triton.jit
def _round_nearest_even_i32(x):
    # fp8_software's helper is one PTX cvt.rni, which the interpreter cannot
    # run; this is the same round-half-even, exact for |x| < 2**23. Old and
    # new kernels share it.
    f = tl.floor(x)
    d = x - f
    fi = f.to(tl.int32)
    return fi + ((d > 0.5) | ((d == 0.5) & ((fi & 1) == 1))).to(tl.int32)


sys.modules[
    "vllm.models.deepseek_v4.common.ops.fp8_software"
]._round_nearest_even_i32 = _round_nearest_even_i32


class _PoisonTorch(types.ModuleType):
    """``torch`` for the module under test: fresh buffers start as NaN / -1."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def _poison(t):
        return t.fill_(float("nan") if t.is_floating_point() else -1)

    def empty(self, *args, **kwargs):
        return self._poison(torch.empty(*args, **kwargs))

    def empty_like(self, x, **kwargs):
        return self._poison(torch.empty_like(x, **kwargs))


@pytest.fixture(autouse=True)
def _poisoned(monkeypatch):
    monkeypatch.setattr(FUSED, "torch", _PoisonTorch("torch"))
    monkeypatch.setattr(ATTN, "torch", _PoisonTorch("torch"))
    yield


def _empty_like(x):
    return _PoisonTorch._poison(torch.empty_like(x))


def _bits(x):
    x = x.contiguous()
    return x.view({4: torch.int32, 2: torch.int16}[x.element_size()])


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _transition_inputs(tokens, seed, mix):
    g = torch.Generator().manual_seed(seed)
    h = FUSED.H
    comb = torch.rand(tokens, 4, 4, generator=g) + 0.05
    inputs = dict(
        residual=torch.randn(tokens, 4, h, generator=g),
        y=torch.randn(tokens, h, generator=g).half(),
        post=torch.rand(tokens, 4, generator=g) * 2.0,
        comb=comb / comb.sum(-1, keepdim=True),
        collapse_pre=torch.rand(tokens, 4, generator=g) + 1e-6,
        norm_weight=torch.randn(h, generator=g),
        fn=None,
        scale=None,
        base=None,
    )
    if mix:
        inputs["fn"] = torch.randn(24, 4 * h, generator=g) * 0.02
        inputs["scale"] = torch.rand(3, generator=g) + 0.5
        inputs["base"] = torch.randn(24, generator=g) * 0.1
    return inputs


def _call(fn, inputs):
    residual = inputs["residual"].clone()
    out, mixes = fn(
        residual,
        inputs["y"],
        inputs["post"],
        inputs["comb"],
        inputs["collapse_pre"],
        inputs["norm_weight"],
        inputs["fn"],
        inputs["scale"],
        inputs["base"],
        1e-20,
        1e-6,
        20,
    )
    return residual, out, mixes


def _assert_transition_equal(old, new):
    assert _same(old[0], new[0]), "residual"
    assert _same(old[1], new[1]), "collapse"
    assert not torch.isnan(new[1]).any()
    if old[2] is None:
        assert new[2] is None
        return
    for name, a, b in zip(("pre", "post", "comb"), old[2], new[2]):
        assert _same(a, b), name
        assert not torch.isnan(b).any(), name


def _counters_zero():
    for counters in FUSED._FT_COUNTERS.values():
        assert int(counters.abs().sum()) == 0


def _gpu_order_sum(self, input):
    # sm_70 order for 4- and 2-element sums (finish3's Sinkhorn: 4-lane
    # butterflies, xor 2 then xor 1); everything else stays numpy's.
    data = input.handle.data
    axis = self.axis
    if (
        axis is None
        or data.dtype.kind != "f"
        or data.ndim == 0
        or data.shape[axis] not in (2, 4)
    ):
        return _NUMPY_SUM(self, input)
    x = [np.take(data, k, axis=axis) for k in range(data.shape[axis])]
    total = x[0] + x[1] if len(x) == 2 else (x[0] + x[2]) + (x[1] + x[3])
    if self.keep_dims:
        total = np.expand_dims(total, axis)
    return self.to_tensor(total.astype(data.dtype), input.dtype)


_NUMPY_SUM = interpreter.ReduceOps.sum


@pytest.fixture
def gpu_sum_order(monkeypatch):
    monkeypatch.setattr(interpreter.ReduceOps, "sum", _gpu_order_sum)
    yield


@pytest.fixture
def variant(monkeypatch):
    """Set the fused transition's timing knobs (outputs must not change)."""

    def apply(**knobs):
        for name, value in knobs.items():
            monkeypatch.setattr(FUSED, name, value)

    return apply


def test_gpu_order_sum_differs_from_numpy(gpu_sum_order):
    # The patched order is live (else the quadrant tests prove nothing).
    @triton.jit
    def _row_sums(x, out):
        i = tl.arange(0, 4)
        tl.store(out + i, tl.sum(tl.load(x + i[:, None] * 4 + i[None, :]), 1))

    x = torch.tensor([[1.0, 2.0**-24, -1.0, 2.0**-24]] * 4)
    out = torch.empty(4)
    _row_sums[(1,)](x, out)
    assert out.tolist() == [2.0**-23] * 4  # (1 - 1) + (2**-24 + 2**-24)


TRANSITION_CASES = (
    [(t, True, 8) for t in range(1, 9)]
    + [(t, False, 1) for t in (1, 2, 5, 6, 8)]
    + [(t, True, g) for t in (1, 6) for g in (1, 2, 3, 4)]
)


class _LaunchSpy:
    """Stands in for a @triton.jit kernel and records each launch's tokens."""

    def __init__(self, kernel, launches):
        self.kernel, self.launches = kernel, launches

    def __getitem__(self, grid):
        self.launches.append(grid[0])
        return self.kernel[grid]


@pytest.mark.parametrize("tokens,mix,groups", TRANSITION_CASES)
def test_transition_fused_bitwise(monkeypatch, gpu_sum_order, tokens, mix, groups):
    monkeypatch.setattr(FUSED, "_V3_GROUPS", groups)
    inputs = _transition_inputs(tokens, 100 + tokens * 7 + groups, mix)
    launches = []
    spy = _LaunchSpy(FUSED._transition_fused3, launches)
    monkeypatch.setattr(FUSED, "_transition_fused3", spy)
    old = _call(FUSED._hc_transition3, inputs)
    new = _call(FUSED._hc_transition_fused, inputs)
    _assert_transition_equal(old, new)
    _counters_zero()
    # One fused launch for the decode graph sizes, the old kernels above them.
    assert launches == ([tokens] if tokens <= FUSED._FT_TOKENS else [])


@pytest.mark.parametrize(
    "knobs",
    [
        dict(_FT_EARLY=False),
        dict(_FT_NORM_PAIRS=False),
        dict(_FT_QUAD=False),
        dict(_FT_EARLY=False, _FT_NORM_PAIRS=False, _FT_QUAD=False),
    ],
    ids=["no_early", "no_pairs", "no_quad", "none"],
)
@pytest.mark.parametrize("tokens,mix", [(6, True), (2, True), (3, False)])
def test_transition_fused_variants(
    monkeypatch, gpu_sum_order, variant, knobs, tokens, mix
):
    monkeypatch.setattr(FUSED, "_V3_GROUPS", 8)
    variant(**knobs)
    inputs = _transition_inputs(tokens, 900 + tokens, mix)
    old = _call(FUSED._hc_transition3, inputs)
    new = _call(FUSED._hc_transition_fused, inputs)
    _assert_transition_equal(old, new)
    _counters_zero()


def test_transition_fused_rearms(monkeypatch, gpu_sum_order):
    # Same counters, back-to-back launches with different shapes and inputs.
    monkeypatch.setattr(FUSED, "_V3_GROUPS", 8)
    for tokens, mix, seed in ((6, True, 1), (3, False, 2), (6, True, 3), (1, True, 4)):
        inputs = _transition_inputs(tokens, seed, mix)
        old = _call(FUSED._hc_transition3, inputs)
        new = _call(FUSED._hc_transition_fused, inputs)
        _assert_transition_equal(old, new)
        _counters_zero()


def test_transition_counter_layout():
    # Token words and (token, chunk) counts on separate 128-byte lines, all
    # inside the buffer for the largest fused batch.
    assert FUSED._FT_LINE * 4 == 128
    assert FUSED.CHUNKS <= FUSED._FT_LINE
    assert FUSED._FT_CHUNK_AT == FUSED._FT_TOKENS * FUSED._FT_LINE
    assert FUSED._FT_SLOTS >= FUSED._FT_CHUNK_AT + FUSED._FT_TOKENS * FUSED._FT_LINE
    # Packed ticket: 8 groups fit the low 3 bits, the all-CTA count stays
    # below the group-0 count's 2**16 step, and the word fits int32 x 8.
    assert 24 // 3 <= 8
    assert FUSED.CHUNKS * 24 < 65536
    assert (FUSED.CHUNKS * 65536 + FUSED.CHUNKS * 24) * 8 < 2**31


def test_transition_dispatch(monkeypatch, gpu_sum_order):
    # Knob on: hc_transition takes the fused path for 1..6 tokens only.
    calls = []
    real = FUSED._hc_transition_fused

    def spy(*args):
        calls.append(args[0].shape[0])
        return real(*args)

    monkeypatch.setattr(FUSED, "_hc_transition_fused", spy)
    inputs = _transition_inputs(2, 9, True)
    monkeypatch.setattr(FUSED, "_FUSE_TRANSITION", False)
    residual_old = inputs["residual"].clone()
    old = FUSED.hc_transition(
        residual_old,
        inputs["y"],
        inputs["post"],
        inputs["comb"],
        inputs["collapse_pre"],
        inputs["norm_weight"],
        inputs["fn"],
        inputs["scale"],
        inputs["base"],
    )
    assert calls == []
    monkeypatch.setattr(FUSED, "_FUSE_TRANSITION", True)
    residual_new = inputs["residual"].clone()
    new = FUSED.hc_transition(
        residual_new,
        inputs["y"],
        inputs["post"],
        inputs["comb"],
        inputs["collapse_pre"],
        inputs["norm_weight"],
        inputs["fn"],
        inputs["scale"],
        inputs["base"],
    )
    assert calls == [2]
    _assert_transition_equal((residual_old, *old), (residual_new, *new))


# ----------------------------------------------------------------------------
# Attention PREP / POST. The old wrappers refuse CPU tensors, so the reference
# below launches the old kernels exactly as apply_rope / short_rms_norm /
# attention_qdq / insert_window_ring do.


def _old_rope(x, positions, table, inverse=False):
    result = _empty_like(x)
    ROPE._rotate[(x.shape[0], x.shape[1])](
        x,
        positions,
        table,
        result,
        table.shape[0] - 1,
        HEADS=x.shape[1],
        D=x.shape[-1],
        INVERSE=inverse,
        BLOCK=triton.next_power_of_2(x.shape[-1]),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result


def _old_rms(x, weight, eps):
    output = _empty_like(x)
    NORM._short_rms[(x.shape[0],)](
        x,
        weight,
        output,
        H=x.shape[1],
        EPS=eps,
        BLOCK=triton.next_power_of_2(x.shape[1]),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def _old_qdq(x):
    result = _empty_like(x)
    ROPE._qdq[(x.numel() // 128,)](
        x,
        result,
        GROUP=128,
        FP4=False,
        E4M3_SCALE=False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result


def _old_ring(ring, values, positions, valid):
    tokens = values.shape[0]
    first = max(0, tokens - OPS.WINDOW_RING)
    OPS._ring_insert[(tokens - first,)](
        values, positions, valid, ring, first, RING=OPS.WINDOW_RING
    )


def _rows(tokens, width, g, scale=1.0):
    x = torch.randn(tokens, width, generator=g) * scale
    x[0, :7] = 0.0
    x[0, 128:256] *= 1e-5  # a group under the QDQ amax floor
    if tokens > 1:
        x[1] = 0.0  # all-zero row: RMS eps and the QDQ amax floor
    if tokens > 2:
        x[2, ::3] *= 3000.0  # near the FP16 top
    return x.clamp(-60000, 60000).half()


def _positions(tokens, length, g):
    # Inside the table, the last row, beyond it (cos/sin on the fly), and 0.
    picks = [0, length - 1, length, length + 977, 5, 123456]
    pos = torch.tensor([picks[i % len(picks)] for i in range(tokens)])
    return (pos + torch.randint(0, 3, (tokens,), generator=g)).to(torch.int64)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 6])
def test_attn_prep_bitwise(tokens, compressed):
    g = torch.Generator().manual_seed(500 + tokens + 50 * compressed)
    length = 64
    table = ROPE.rope_table(length, compressed=compressed, device="cpu")
    q = _rows(tokens, 16 * 512, g).view(tokens, 16, 512)
    kv = _rows(tokens, 512, g, scale=0.3)
    weight = torch.rand(512, generator=g) + 0.5
    positions = _positions(tokens, length, g)
    query_old = _old_rope(q, positions, table)
    window_old = _old_qdq(
        _old_rope(_old_rms(kv, weight, 1e-20).unsqueeze(1), positions, table).view(
            tokens, 512
        )
    )
    query_new, window_new = ATTN._prep_launch(q, kv, weight, 1e-20, positions, table)
    assert _same(query_old, query_new), "query"
    assert _same(window_old, window_new), "window"
    assert not torch.isnan(window_new.float()).any()


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("tokens", [1, 2, 5, 6, 7, 8])
def test_attn_post_bitwise(tokens, ring):
    g = torch.Generator().manual_seed(900 + tokens + 50 * ring)
    length = 64
    table = ROPE.rope_table(length, device="cpu")
    output = _rows(tokens, 16 * 512, g).view(tokens, 16, 512)
    positions = _positions(tokens, length, g)
    if ring:
        # Consecutive decode positions (no ring slot is written twice).
        positions = torch.arange(tokens, dtype=torch.int64) + 300 + tokens
        valid = torch.ones(tokens, dtype=torch.bool)
        valid[-1] = tokens < 3  # an invalid token: not written
        values = _rows(tokens, 512, g)
        ring_old = torch.randn(OPS.WINDOW_RING, 512, generator=g).half()
        ring_new = ring_old.clone()
        _old_ring(ring_old, values, positions, valid)
    out_old = _old_qdq(
        _old_rope(output, positions, table, inverse=True).reshape(tokens, 2, 4096)
    )
    out_new = ATTN._post_launch(
        output,
        positions,
        table,
        2,
        ring_new if ring else None,
        values if ring else None,
        valid if ring else None,
    )
    assert _same(out_old, out_new), "output"
    if ring:
        assert _same(ring_old, ring_new), "ring"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
