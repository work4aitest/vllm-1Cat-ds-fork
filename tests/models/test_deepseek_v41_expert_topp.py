# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 lossy decode expert top-p prune (CPU).

``expert_topp.prune`` must equal a line-by-line transcription of TensorFold's
router_gemv.cu ``prune_row`` (fp32, op by op) bit for bit, leave untouched rows
untouched, drop to id -1 with weight 0, and stay off unless the environment
asks. ``check_path`` must refuse every route consumer that indexes with the id.
The module is loaded from its file (it imports only torch); the model hook,
the draft opt-out and the env registration are checked from source.

    python tests/models/test_deepseek_v41_expert_topp.py   # or pytest
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "vllm" / "models" / "deepseek_v41"
SRC = PKG / "expert_topp.py"


def _load(env=None):
    name = "v41_expert_topp_under_test"
    saved = dict(os.environ)
    try:
        for k in [k for k in os.environ if k.startswith("VLLM_V41_PRUNE_")]:
            del os.environ[k]
        os.environ.update(env or {})
        spec = importlib.util.spec_from_file_location(name, SRC)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses resolve the module by name
        spec.loader.exec_module(mod)
        return mod
    finally:
        os.environ.clear()
        os.environ.update(saved)


ET = _load()
Rule = ET.Rule


def reference_row(w, ids, rule, scale=None):
    """router_gemv.cu prune_row for one row, fp32 op by op."""

    def f32(x):
        return torch.tensor(x, dtype=torch.float32)

    K = len(w)
    W = [f32(x) for x in w]
    total = f32(0.0)
    for i in range(K):
        total = total + W[i]
    f = [W[i] / total for i in range(K)]
    rank = [
        sum(1 for j in range(K) if f[j] > f[i] or (f[j] == f[i] and j < i))
        for i in range(K)
    ]
    excl = [None] * K
    acc = f32(0.0)
    for r in range(K):
        for i in range(K):
            if rank[i] == r:
                excl[i] = acc
                acc = acc + f[i]
    topp_on = 0.0 < rule.topp < 1.0
    keep, ks = [], f32(0.0)
    for i in range(K):
        mass = (bool(excl[i] < rule.topp) if topp_on else True) and bool(
            f[i] >= rule.min_w
        )
        k = mass or rank[i] < rule.min_k
        keep.append(k)
        ks = ks + (W[i] if k else f32(0.0))
    if all(keep) or rule.min_k >= K:
        return list(w), list(ids)
    s = total if scale is None else f32(scale)
    out_w, out_i = [], []
    for i in range(K):
        if keep[i]:
            kw = W[i] if rule.renorm == "orig" else s * (W[i] / ks)
            out_w.append(float(kw))
            out_i.append(ids[i])
        else:
            out_w.append(0.0)
            out_i.append(-1)
    return out_w, out_i


def _router(rows, k=6, seed=0, scale=1.5):
    """Rows shaped like the V4.1 router: sqrt(softplus) of top-k, scaled."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, 384, generator=g) * 2.0
    scores = torch.nn.functional.softplus(logits).sqrt()
    ids = scores.topk(k, dim=-1).indices
    p = scores.gather(1, ids)
    p = p / p.sum(-1, keepdim=True)
    return (p * scale).float().contiguous(), ids


RULES = [
    Rule(0.85, 0.0, 3, "kept"),
    Rule(0.7, 0.0, 1, "kept"),
    Rule(0.5, 0.0, 2, "orig"),
    Rule(0.0, 0.12, 2, "kept"),
    Rule(0.9, 0.05, 3, "orig"),
]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("rule", RULES, ids=str)
@pytest.mark.parametrize("scale", [None, 1.5])
def test_matches_reference_bit_for_bit(rule, seed, scale):
    w, ids = _router(256, seed=seed)
    nw, ni = ET.prune(w, ids, rule, scale)
    for r in range(w.shape[0]):
        ew, ei = reference_row(w[r].tolist(), ids[r].tolist(), rule, scale)
        assert ni[r].tolist() == ei, r
        got = nw[r]
        want = torch.tensor(ew, dtype=torch.float32)
        assert torch.equal(got, want), (r, got, want)


def test_production_rule_drops_some_and_keeps_floor():
    w, ids = _router(512, seed=7)
    nw, ni = ET.prune(w, ids, Rule(0.85, 0.0, 3, "kept"), 1.5)
    kept = (ni >= 0).sum(1)
    assert int(kept.min()) >= 3
    assert int((kept < 6).sum()) > 0
    # Kept weights renormalize to the routed scaling factor.
    torch.testing.assert_close(nw.sum(1), torch.full((512,), 1.5))
    assert torch.equal(nw[ni < 0], torch.zeros_like(nw[ni < 0]))


def test_untouched_rows_are_bit_identical_and_inputs_unchanged():
    w = torch.tensor([[0.25] * 6, [0.9, 0.02, 0.02, 0.02, 0.02, 0.02]])
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    w0, i0 = w.clone(), ids.clone()
    nw, ni = ET.prune(w, ids, Rule(0.85, 0.0, 3, "kept"))
    assert torch.equal(w, w0) and torch.equal(ids, i0)
    # Uniform row: excl reaches 0.85 only at the last slot, so all are kept.
    assert torch.equal(nw[0], w[0]) and torch.equal(ni[0], ids[0])
    assert ni[1].tolist() == [7, 8, 9, -1, -1, -1]


def test_ties_break_to_the_lower_slot():
    w = torch.tensor([[0.1, 0.3, 0.3, 0.1, 0.1, 0.1]])
    ids = torch.arange(6).view(1, 6)
    _, ni = ET.prune(w, ids, Rule(0.5, 0.0, 1, "kept"))
    assert ni.tolist() == [[-1, 1, 2, -1, -1, -1]]
    _, ni = ET.prune(w, ids, Rule(0.0, 0.11, 3, "kept"))
    # Ranks 0..2 are slots 1, 2, 0 (lower slot wins the 0.1 tie).
    assert ni.tolist() == [[0, 1, 2, -1, -1, -1]]


def test_min_k_at_or_above_k_is_identity():
    w, ids = _router(16)
    nw, ni = ET.prune(w, ids, Rule(0.5, 0.0, 6, "kept"))
    assert nw is w and ni is ids


def test_dtypes_preserved():
    w, ids = _router(32)
    nw, ni = ET.prune(w.half(), ids.int(), Rule(0.85))
    assert nw.dtype == torch.float16 and ni.dtype == torch.int32
    nw, ni = ET.prune(w, ids, Rule(0.85))
    assert nw.dtype == torch.float32 and ni.dtype == torch.int64


def test_shape_errors():
    w, ids = _router(4)
    with pytest.raises(ValueError):
        ET.prune(w, ids[:, :5], Rule(0.85))
    w8, i8 = _router(4, k=8)
    with pytest.raises(ValueError):
        ET.prune(w8, i8, Rule(0.85))


def test_parse_defaults_off_and_values():
    assert ET.parse({}) is None
    assert ET.parse({"VLLM_V41_PRUNE_TOPP": "0"}) is None
    assert ET.parse({"VLLM_V41_PRUNE_TOPP": "off"}) is None
    assert ET.parse({"VLLM_V41_PRUNE_TOPP": "0.85"}) == Rule(0.85, 0.0, 3, "kept")
    env = {
        "VLLM_V41_PRUNE_TOPP": "0.7",
        "VLLM_V41_PRUNE_MIN_W": "0.05",
        "VLLM_V41_PRUNE_MIN_K": "2",
        "VLLM_V41_PRUNE_RENORM": "orig",
    }
    assert ET.parse(env) == Rule(0.7, 0.05, 2, "orig")
    assert ET.parse({"VLLM_V41_PRUNE_MIN_W": "0.1"}) == Rule(0.0, 0.1, 3, "kept")


@pytest.mark.parametrize(
    "env",
    [
        {"VLLM_V41_PRUNE_TOPP": "1"},
        {"VLLM_V41_PRUNE_TOPP": "-0.1"},
        {"VLLM_V41_PRUNE_TOPP": "x"},
        {"VLLM_V41_PRUNE_MIN_W": "1.5"},
        {"VLLM_V41_PRUNE_MIN_K": "0"},
        {"VLLM_V41_PRUNE_MIN_K": "7"},
        {"VLLM_V41_PRUNE_MIN_K": "a"},
        {"VLLM_V41_PRUNE_RENORM": "dup"},
    ],
)
def test_parse_rejects(env):
    with pytest.raises(ValueError):
        ET.parse(env)


def test_bad_env_fails_at_import():
    code = (
        "import importlib.util, sys;"
        f"s = importlib.util.spec_from_file_location('m', {str(SRC)!r});"
        "m = importlib.util.module_from_spec(s); sys.modules['m'] = m;"
        "s.loader.exec_module(m)"
    )
    env = dict(os.environ, VLLM_V41_PRUNE_TOPP="2")
    r = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert r.returncode != 0 and "VLLM_V41_PRUNE_TOPP" in r.stderr


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Resident:
    pass


def _experts(**over):
    qm = _NS(is_v41=True, dp4a_admitted=True, expert_trace_tokens=0, expert_cache=None)
    router = _NS(eplb_state=None, capture_fn=None)
    ex = _NS(
        quant_method=qm,
        router=router,
        expert_map=None,
        gguf_w2=torch.empty(2, 1280, 1),
    )
    for k, v in over.items():
        target = qm if hasattr(qm, k) else router if hasattr(router, k) else ex
        setattr(target, k, v)
    return ex


def _check(ex, em=True):
    ET.check_path(ex, em_ready=lambda: em, resident_type=_Resident)


def test_check_path_accepts_verified_path():
    _check(_experts())
    _check(_experts(expert_cache=_NS(runtime=_Resident())))


@pytest.mark.parametrize(
    "over, needle",
    [
        ({"is_v41": False}, "native V4.1"),
        ({"dp4a_admitted": False}, "dp4a"),
        ({"expert_trace_tokens": 8}, "tracing"),
        ({"expert_map": torch.zeros(4)}, "expert map"),
        ({"eplb_state": object()}, "EPLB"),
        ({"capture_fn": print}, "capture"),
        ({"expert_cache": _NS(runtime=object())}, "resident"),
        ({"gguf_w2": torch.empty(2, 5120, 1)}, "row-split"),
    ],
)
def test_check_path_refuses(over, needle):
    with pytest.raises(RuntimeError, match=needle):
        _check(_experts(**over))
    with pytest.raises(RuntimeError, match="expert-major"):
        _check(_experts(), em=False)


def test_active_rule_gates_rows_and_layers():
    mod = _NS(prune_routes=True, experts=_experts())
    assert ET.active_rule(mod, 1) is None  # RULE is None
    on = _load({"VLLM_V41_PRUNE_TOPP": "0.85"})
    calls = []
    on.check_path = lambda experts: calls.append(experts)
    assert on.active_rule(mod, 6) == on.RULE
    assert on.active_rule(mod, 7) is None
    assert on.active_rule(_NS(prune_routes=False), 1) is None
    assert len(calls) == 1


def test_route_hook_off_on_and_row_gate():
    w, ids = _router(6, seed=3)
    mod = _NS(prune_routes=True, experts=_experts())
    assert ET.route_hook(mod, w, ids, 1.5) == (w, ids)  # RULE is None
    on = _load({"VLLM_V41_PRUNE_TOPP": "0.85"})
    calls = []
    on.check_path = lambda experts: calls.append(experts)
    nw, ni = on.route_hook(mod, w, ids, 1.5)
    ew, ei = on.prune(w, ids, on.RULE, 1.5)
    assert torch.equal(nw, ew) and torch.equal(ni, ei)
    assert int((ni < 0).sum()) > 0
    w7, i7 = _router(7, seed=3)
    assert on.route_hook(mod, w7, i7, 1.5) == (w7, i7)  # prompt rows untouched
    assert len(calls) == 1  # checked once, at the first call
    draft = _NS(prune_routes=False, experts=None)
    assert on.route_hook(draft, w, ids, 1.5) == (w, ids)


def _class(tree, name):
    return next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name
    )


def _flag(cls):
    for n in cls.body:
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "prune_routes" for t in n.targets
        ):
            return n.value.value
    return None


def test_model_hooks_both_route_paths_and_draft_opts_out():
    model = ast.parse((PKG / "model.py").read_text())
    moe = _class(model, "V41MoE")
    assert _flag(moe) is True
    route = next(
        n for n in moe.body if isinstance(n, ast.FunctionDef) and n.name == "_route"
    )
    returns = [n for n in ast.walk(route) if isinstance(n, ast.Return)]
    assert len(returns) == 2
    values = [r.value for r in returns]
    # Fused router: returns route_topk's output, the rule passed into its
    # Triton epilogue (no extra launch). Unfused fallback: the torch prune.
    assert sum(isinstance(v, ast.Name) for v in values) == 1
    hooks = [v for v in values if isinstance(v, ast.Call)]
    assert len(hooks) == 1 and hooks[0].func.id == "route_hook"
    calls = {ast.unparse(n.func): n for n in ast.walk(route) if isinstance(n, ast.Call)}
    assert "active_rule" in calls
    assert any(k.arg == "prune" for k in calls["route_topk"].keywords)
    draft = _class(ast.parse((PKG / "dspark.py").read_text()), "V41DraftMoE")
    assert _flag(draft) is False


def test_env_knobs_registered_with_off_defaults():
    src = (ROOT / "vllm" / "envs.py").read_text()
    defaults = {
        "VLLM_V41_PRUNE_TOPP": "0",
        "VLLM_V41_PRUNE_MIN_W": "0",
        "VLLM_V41_PRUNE_MIN_K": "3",
        "VLLM_V41_PRUNE_RENORM": "kept",
    }
    for name, d in defaults.items():
        assert f'    {name}: str = "{d}"\n' in src
        assert f'lambda: os.getenv("{name}", "{d}")' in src
    assert ET.parse(defaults) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
