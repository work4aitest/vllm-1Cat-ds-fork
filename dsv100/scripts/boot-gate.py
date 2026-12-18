#!/usr/bin/env python3
"""boot-gate.py — check the V4.1 hard boot assertions BEFORE spending 4 minutes.

`DeepseekV41ForCausalLM.__init__`
(src-pp2/vllm/models/deepseek_v41/model.py:1336-1356) raises ValueError unless
nine conditions hold. Two of them are decided by switches that `run-pp2/rec.env`
does NOT contain — `VLLM_V41_PACKED_KV` and `VLLM_V41_SESSION_PREFIX` are
appended by `run_serve.sh`. Getting those wrong fails the boot *after* the
weights finish loading, which is the most expensive possible moment to find out.

This resolves the same switch set that `run_serve.sh` builds (env.sh -> rec.env ->
the four run_serve additions), then compares it against the profile YAML that
start-pp2.sh would launch.

Usage:
    boot-gate.py [PROFILE.yaml]

Exit status: 0 all assertions pass, 1 a violation, 2 cannot evaluate.
"""

from __future__ import annotations

import os
import sys

ENGINE = "/opt/dsv100-engine"
RUN = os.path.join(ENGINE, "run-pp2")

# run_serve.sh:30 — appended AFTER rec.env, so they win over anything there.
RUN_SERVE_ADDITIONS = {
    "VLLM_V41_DOWN_ROWS": "1",
    "VLLM_V41_SESSION_PREFIX": "1",
    "VLLM_V41_PACKED_KV": "1",
    "VLLM_V41_INDEX_TILE_MB": "32",
}


def load_switch_set() -> None:
    """Reproduce run_serve.sh's environment exactly, into os.environ."""
    os.environ.setdefault("ENGINE_HOME", ENGINE)
    rec = os.path.join(RUN, "rec.env")
    if os.path.exists(rec):
        for raw in open(rec):
            line = raw.strip()
            if not line.startswith("export ") or "=" not in line:
                continue
            key, _, value = line[len("export "):].partition("=")
            value = value.split("#", 1)[0].strip().strip('"').strip("'")
            os.environ[key] = value.replace("${ENGINE_HOME}", ENGINE)
    os.environ.update(RUN_SERVE_ADDITIONS)


def main(argv: list[str]) -> int:
    try:
        import yaml
    except ImportError:
        print("boot-gate: pyyaml missing from this interpreter", file=sys.stderr)
        return 2

    profile = argv[1] if len(argv) > 1 else os.path.join(RUN, "serve-pp2.yaml")
    if not os.path.isabs(profile):
        profile = os.path.join(RUN, profile)
    if not os.path.exists(profile):
        print(f"boot-gate: no profile at {profile}", file=sys.stderr)
        return 2

    load_switch_set()

    # envs.py reads os.environ through accessors, so it must be imported after
    # the switch set is in place.
    from vllm import envs

    y = yaml.safe_load(open(profile))
    packed = envs.VLLM_V41_PACKED_KV == "1"
    session = envs.VLLM_V41_SESSION_PREFIX == "1"
    length_limit = 524288 if packed else 16384

    checks: list[tuple[str, object, str, bool]] = []

    def add(name, observed, detail, ok):
        checks.append((name, observed, detail, ok))

    # model.py:1338 — Volta fp16 only.
    add("dtype fp16", y.get("dtype", "half"), "model_config.dtype == torch.float16",
        y.get("dtype", "half") in ("half", "float16"))

    # model.py:1339 — TP4 exactly, PP in {1,2}, no DP, no expert parallel.
    tp = y.get("tensor-parallel-size")
    pp = y.get("pipeline-parallel-size")
    add("tp == 4", tp, "world size must be 4", tp == 4)
    add("pp in (1,2)", pp, "pipeline stages", pp in (1, 2))
    add("dp == 1", y.get("data-parallel-size", 1), "data parallel size",
        y.get("data-parallel-size", 1) == 1)
    ep = y.get("enable-expert-parallel", False)
    add("expert-parallel off", ep, "expert parallel must be off", not ep)

    # model.py:1345 — one request at a time.
    add("max_num_seqs == 1", y.get("max-num-seqs"), "single sequence",
        y.get("max-num-seqs") == 1)

    # model.py:1346 — async scheduling requires the experimental switch.
    async_on = bool(y.get("async-scheduling", False)) and not y.get("no-async-scheduling", False)
    async_ok = (not async_on) or envs.VLLM_V41_ASYNC == "1"
    add("async scheduling", "on" if async_on else "off",
        "VLLM_V41_ASYNC must be 1 when async is on", async_ok)

    # model.py:1348 — chunk ceiling.
    mbt = y.get("max-num-batched-tokens")
    add("batched_tokens <= 16384", mbt, "chunk ceiling", isinstance(mbt, int) and mbt <= 16384)

    # model.py:1349 — the length ceiling depends on PACKED_KV, which rec.env
    # does not set. This is the check worth running before every boot.
    ml = y.get("max-model-len")
    add("max_model_len <= %d" % length_limit, ml,
        "PACKED_KV=%s sets the ceiling to %d" % ("1" if packed else "0", length_limit),
        isinstance(ml, int) and ml <= length_limit)

    # model.py:1351 — prefix caching needs the session-prefix switch.
    pc = y.get("enable-prefix-caching", False)
    add("prefix caching", "on" if pc else "off",
        "VLLM_V41_SESSION_PREFIX=1 required when on", (not pc) or session)

    width = max(len(n) for n, *_ in checks)
    failed = 0
    print("profile %s" % profile)
    print("switches PACKED_KV=%s SESSION_PREFIX=%s ASYNC=%s"
          % (envs.VLLM_V41_PACKED_KV, envs.VLLM_V41_SESSION_PREFIX, envs.VLLM_V41_ASYNC))
    for name, observed, detail, ok in checks:
        if not ok:
            failed += 1
        print("  %-4s %-*s = %-12r %s"
              % ("OK" if ok else "FAIL", width, name, observed, detail))

    if failed:
        print("\nboot-gate: %d violation(s); the engine would raise at model init"
              % failed)
        return 1
    print("\nboot-gate: all %d assertions pass" % len(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
