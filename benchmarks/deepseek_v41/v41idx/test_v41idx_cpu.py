# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of VLLM_V41_INDEX_TILED (no GPU): run with CUDA_VISIBLE_DEVICES=.

  1. knob-off identity: attention_ops.py with the VLLM_V41_INDEX_TILED edit
     undone (the getenv import, the _INDEX_TILED assignment, the module-level
     "if _INDEX_TILED: import index_tiled", and the call-site
     "if _INDEX_TILED: ... elif" unwrapped to its else branch) is AST-identical
     to the base file (--base), and _INDEX_TILED is False for "", "0", unset.
  2. index_tiled.py: knob parsing, library path, fail-fast load (OSError for a
     missing .so), ValueError for heads outside {4, 8} / more than 64 rows,
     RuntimeError from the op's own argument checks (--lib: a v41idx.so, a
     CPU build is enough).
  3. host bit-exactness (--host-test): v41idx_host_test.cu (the kernel bodies
     compiled for the host, run with the persistent-CTA schedule on
     NaN-poisoned shared memory, against a transliteration of the deployed
     kernel and an independent OCP E2M1 / E8M0 decoder), and the same test
     built with the summation order reversed must report mismatches.
Prints one line per check and "ALL OK" / "FAILED"; exit 0 only on ALL OK.
"""

import argparse
import ast
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OPS = os.path.join(ROOT, "vllm", "models", "deepseek_v41", "attention_ops.py")
WRAP = os.path.join(ROOT, "vllm", "models", "deepseek_v41", "index_tiled.py")
results = []


def report(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")


# ---------------------------------------------------------------- 1. knob off
def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


class _Undo(ast.NodeTransformer):
    """Undo the VLLM_V41_INDEX_TILED edit; record what was removed."""

    def __init__(self):
        self.removed = []

    def _kind(self, node):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "os"
            and [(a.name, a.asname) for a in node.names]
            == [("getenv", "_v41idx_getenv")]
        ):
            return "import getenv"
        if isinstance(node, ast.Assign) and any(
            _is_name(t, "_INDEX_TILED") for t in node.targets
        ):
            return "assign"
        if isinstance(node, ast.If) and _is_name(node.test, "_INDEX_TILED"):
            return "if-unwrap" if node.orelse else "if"
        return None

    def generic_visit(self, node):
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                kept = []
                for item in value:
                    kind = self._kind(item) if isinstance(item, ast.stmt) else None
                    if kind:
                        self.removed.append((kind, item))
                        if kind == "if-unwrap":
                            kept.extend(self.visit(s) for s in item.orelse)
                        continue
                    kept.append(self.visit(item) if isinstance(item, ast.AST) else item)
                setattr(node, field, kept)
            elif isinstance(value, ast.AST):
                setattr(node, field, self.visit(value))
        return node


def check_knob_off(ops_path, base_path):
    if not base_path:
        report("knob-off AST identity", False, "--base not given")
        return
    base = ast.parse(open(base_path).read())
    new_src = open(ops_path).read()
    new = ast.parse(new_src)
    undo = _Undo()
    undo.visit(new)
    same = ast.dump(base) == ast.dump(new)
    kinds = sorted(k for k, _ in undo.removed)
    report(
        "knob-off AST identity (attention_ops.py with the INDEX_TILED edit undone "
        "== base)",
        same and kinds == ["assign", "if", "if-unwrap", "import getenv"],
        f"removed {kinds}",
    )
    assign = [n for k, n in undo.removed if k == "assign"]
    env_ok = (
        len(assign) == 1
        and ast.unparse(assign[0].value)
        == "_v41idx_getenv('VLLM_V41_INDEX_TILED', '0') not in ('', '0')"
    )
    # index_tiled is imported and used only inside the removed statements, and
    # the unwrapped branch keeps only the else part (the deployed code).
    refs = new_src.count("index_tiled")
    removed_refs = sum(
        ast.unparse(n).count("index_tiled") - sum(
            ast.unparse(s).count("index_tiled") for s in n.orelse
        )
        for k, n in undo.removed
        if isinstance(n, ast.If)
    )
    report(
        "knob-off reachability (_INDEX_TILED = getenv(...) not in ('', '0'); "
        "index_tiled only behind it)",
        env_ok and refs == removed_refs and refs >= 2,
        f"index_tiled refs {refs}, inside the _INDEX_TILED branches {removed_refs}",
    )
    expr = "__import__('os').getenv('VLLM_V41_INDEX_TILED', '0') not in ('', '0')"
    got = {}
    for knob in (None, "", "0", "1"):
        env = dict(os.environ)
        env.pop("VLLM_V41_INDEX_TILED", None)
        if knob is not None:
            env["VLLM_V41_INDEX_TILED"] = knob
        out = subprocess.run(
            [sys.executable, "-I", "-c", f"print({expr})"],
            env=env, capture_output=True, text=True, check=True,
        ).stdout.strip()
        got[knob] = out
    report(
        "knob values (unset, '', '0' -> off; '1' -> on)",
        got == {None: "False", "": "False", "0": "False", "1": "True"},
        str(got),
    )


# ----------------------------------------------------------- 2. index_tiled.py
WRAP_SNIPPET = r"""
import importlib.util, json, os, sys
out = {{}}
try:
    spec = importlib.util.spec_from_file_location("index_tiled_under_test", {wrap!r})
    it = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(it)
    out["import"] = "ok"
    out["loaded"] = hasattr(it, "LIBRARY")
    out["path"] = it.library_path()
    if out["loaded"]:
        import torch
        def call(heads, tokens):
            o = torch.zeros(tokens, 64, dtype=torch.float16)
            q = torch.zeros(tokens * heads, 128, dtype=torch.float16)
            w = torch.zeros(tokens * heads, dtype=torch.float16)
            k = torch.zeros(64, 68, dtype=torch.uint8)
            p = torch.zeros(tokens, dtype=torch.int64)
            try:
                it.scores(o, q, w, k, p, heads, 1)
                return "returned"
            except Exception as e:
                return type(e).__name__ + ": " + str(e)[:120]
        out["heads16"] = call(16, 1)
        out["heads8_t9"] = call(8, 9)
        out["heads4_t17"] = call(4, 17)
        out["heads8_cpu"] = call(8, 6)
        out["version"] = int(torch.ops.v41idx.version())
except Exception as e:
    out["import"] = type(e).__name__ + ": " + str(e)[:160]
print("JSON " + json.dumps(out))
"""


def _wrap(env_extra, wrap):
    import json

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("VLLM_V41_INDEX_TILED") and k != "VLLM_V41K_LIB"
    }
    env.update(env_extra)
    env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as d:
        # outside any source tree: vllm.logger comes from the interpreter's vllm
        r = subprocess.run(
            [sys.executable, "-I", "-c", WRAP_SNIPPET.format(wrap=wrap)],
            env=env, capture_output=True, text=True, cwd=d,
        )
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("JSON ")]
    if not line:
        return {"import": f"no output rc={r.returncode}: {r.stderr[-300:]}"}
    return json.loads(line[-1][5:])


def check_wrapper(lib, wrap):
    root = wrap
    off = _wrap({}, root)
    report(
        "index_tiled knob unset: imports, loads nothing",
        off.get("import") == "ok" and off.get("loaded") is False,
        str(off),
    )
    bad = _wrap({"VLLM_V41_INDEX_TILED": "2"}, root)
    report(
        "index_tiled knob 2 -> ValueError at import",
        str(bad.get("import", "")).startswith("ValueError"),
        str(bad.get("import")),
    )
    derived = _wrap(
        {"VLLM_V41K_LIB": "/x/benchmarks/deepseek_v41/v41k-diet1103/build/v41k.so"},
        root,
    )
    report(
        "library path derived from VLLM_V41K_LIB",
        derived.get("path") == "/x/benchmarks/deepseek_v41/v41idx/build/v41idx.so",
        str(derived.get("path")),
    )
    missing = _wrap(
        {"VLLM_V41_INDEX_TILED": "1", "VLLM_V41_INDEX_TILED_LIB": "/nonexistent/v41idx.so"},
        root,
    )
    report(
        "knob 1 + missing .so -> OSError at import (no fallback)",
        str(missing.get("import", "")).startswith("OSError"),
        str(missing.get("import"))[:120],
    )
    if not lib:
        report("index_tiled with a real .so", False, "--lib not given")
        return
    on = _wrap({"VLLM_V41_INDEX_TILED": "1", "VLLM_V41_INDEX_TILED_LIB": lib}, root)
    ok = (
        on.get("import") == "ok"
        and on.get("loaded") is True
        and on.get("version") == 1
        and str(on.get("heads16", "")).startswith("ValueError")
        and str(on.get("heads8_t9", "")).startswith("ValueError")
        and str(on.get("heads4_t17", "")).startswith("ValueError")
        and str(on.get("heads8_cpu", "")).startswith("RuntimeError")
        and "one CUDA device" in str(on.get("heads8_cpu", ""))
    )
    report(
        "knob 1 + .so: loads (version 1); heads 16 / 72 rows / 68 rows raise "
        "ValueError; CPU tensors raise the op's RuntimeError",
        ok,
        str(on),
    )


# ------------------------------------------------------------ 3. host test
def check_host(nvcc, workdir):
    src = os.path.join(HERE, "v41idx_host_test.cu")
    os.makedirs(workdir, exist_ok=True)
    for name, defs, args, want in (
        ("host_test", [], [], "ALL OK"),
        ("host_test_mutant", ["-DV41IDX_MUTANT_ORDER"], ["--expect-mismatch"], "MUTANT KILLED"),
    ):
        exe = os.path.join(workdir, name)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        c = subprocess.run(
            [nvcc, "-std=c++17", "-O2", "-DV41IDX_HOST_TEST", *defs, src, "-o", exe],
            env=env, capture_output=True, text=True, cwd=HERE,
        )
        if c.returncode != 0:
            report(f"host {name} compile", False, c.stderr[-400:])
            continue
        r = subprocess.run([exe, *args], env=env, capture_output=True, text=True)
        tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-3:]
        report(
            f"host {name} ({want})",
            r.returncode == 0 and any(ln.strip() == want for ln in tail),
            " | ".join(tail)[:300],
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", default=OPS, help="attention_ops.py to check")
    ap.add_argument("--base", help="base attention_ops.py (deployed or 7e9a15686)")
    ap.add_argument("--knob-off-only", action="store_true")
    ap.add_argument("--lib", help="a v41idx.so (CPU build is enough)")
    ap.add_argument("--wrap", default=WRAP,
                    help="index_tiled.py to check (loaded by path; the rest of "
                    "vllm comes from the interpreter)")
    ap.add_argument("--host-test", action="store_true")
    ap.add_argument("--nvcc", default="/usr/local/cuda-12.8/bin/nvcc")
    ap.add_argument("--workdir", default=os.path.join(tempfile.gettempdir(), "v41idx-host"))
    a = ap.parse_args()
    check_knob_off(a.ops, a.base)
    if not a.knob_off_only:
        check_wrapper(a.lib, a.wrap)
        if a.host_test:
            check_host(a.nvcc, a.workdir)
    ok = all(results) and len(results) > 0
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
