#!/usr/bin/env bash
# selftest-smoke-probe.sh: prove the /proc scan in smoke.sh section 3 actually
# finds the worker processes and compares their environments, without needing a
# loaded model.
#
# It creates one process group of 8 python children that all carry the switch
# environment, then runs the exact probe body smoke.sh uses against that group,
# and finally a decoy group that must NOT be picked up.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/opt/dsv100-engine/.venv-pp2/bin/python}
[ -x "$PY" ] || PY=python3

work=$(mktemp -d)
trap 'kill -- -$PGID 2>/dev/null; kill -- -$DECOY 2>/dev/null; rm -rf "$work"' EXIT

# The real workers are python processes, so the self-test uses python too: a
# `sleep` child would be filtered out by the exe check and prove nothing.
SLEEPER='import time; time.sleep(120)'

# --- 8 python workers in one process group, each holding the switch env --------
setsid env VLLM_V41_EXPERT_DIET=3 VLLM_V41_INDEX_TILED=1 NCCL_P2P_LEVEL=NVL \
    "$PY" -c "
import os, subprocess, sys, time
kids = [subprocess.Popen([sys.executable, '-c', \"$SLEEPER\"]) for _ in range(8)]
print(os.getpgrp(), flush=True)
time.sleep(120)
" > "$work/pgid" &
sleep 2
PGID=$(cat "$work/pgid")
echo "worker group: $PGID"

# --- a decoy group WITHOUT the switches, to prove selection is by group --------
setsid env ONLY_DECOY=1 "$PY" -c "$SLEEPER" &
sleep 1
DECOY=$(ps -o pgid= -p $! | tr -d ' ')
echo "decoy group:  $DECOY"

# --- the probe body, copied from smoke.sh -------------------------------------
probe() {
  SMOKE_SW=$1 SMOKE_PG=$2 SMOKE_EXE=$3 "$PY" - <<'PYEOF'
import os, sys

pg = int(os.environ["SMOKE_PG"])
want_exe = os.environ.get("SMOKE_EXE", "python")
sw = [x for x in os.environ.get("SMOKE_SW", "").splitlines() if x]

pids = []
for e in os.listdir("/proc"):
    if not e.isdigit():
        continue
    try:
        sig = open("/proc/%s/stat" % e).read()
        rest = sig[sig.rindex(")") + 2:].split()
        if int(rest[2]) != pg:
            continue
        exe = os.path.basename(os.readlink("/proc/%s/exe" % e))
    except (OSError, ValueError, IndexError):
        continue
    if exe.startswith(want_exe):
        pids.append((int(e), exe))

print("WORKERS %d" % len(pids))
envs = []
for p, _ in pids:
    try:
        raw = open("/proc/%d/environ" % p, "rb").read()
    except OSError:
        raw = b""
    envs.append(set(x.decode("utf-8", "replace") for x in raw.split(b"\0") if x))

missing, partial = [], []
for kv in sw:
    hit = sum(1 for s in envs if kv in s)
    if hit == 0:
        missing.append(kv)
    elif hit < len(envs):
        partial.append((kv, hit))

for kv in missing:
    print("MISS %s" % kv)
for kv, hit in partial:
    print("PART %s %d/%d" % (kv, hit, len(envs)))
print("EXPECTED %d" % len(sw))
print("MISSING %d" % len(missing))
PYEOF
}

fails=0
echo
echo "=== A. switches present in the worker group ==="
out=$(probe "$(printf 'VLLM_V41_EXPERT_DIET=3\nVLLM_V41_INDEX_TILED=1\nNCCL_P2P_LEVEL=NVL')" "$PGID" python)
echo "$out" | sed 's/^/    /'
grep -q '^MISSING 0$' <<<"$out" || { echo "  FAIL: expected MISSING 0"; fails=$((fails+1)); }
n=$(sed -n 's/^WORKERS //p' <<<"$out")
[ "${n:-0}" -ge 8 ] || { echo "  FAIL: expected >= 8 workers, got ${n:-0}"; fails=$((fails+1)); }

echo
echo "=== B. a switch that is absent must be reported ==="
out=$(probe "$(printf 'VLLM_V41_EXPERT_DIET=3\nVLLM_V41_NOT_SET=9')" "$PGID" python)
echo "$out" | sed 's/^/    /'
grep -q '^MISS VLLM_V41_NOT_SET=9$' <<<"$out" || { echo "  FAIL: absent switch not reported"; fails=$((fails+1)); }
grep -q '^MISSING 1$' <<<"$out" || { echo "  FAIL: expected MISSING 1"; fails=$((fails+1)); }

echo
echo "=== C. the decoy group must not be selected ==="
out=$(probe "$(printf 'ONLY_DECOY=1')" "$DECOY" python)
echo "$out" | sed 's/^/    /'
grep -q '^MISSING 0$' <<<"$out" || { echo "  FAIL: decoy group's own env not found"; fails=$((fails+1)); }
# And the worker switches must be absent from it, proving the two groups are separate.
out=$(probe "$(printf 'VLLM_V41_EXPERT_DIET=3')" "$DECOY" python)
grep -q '^MISSING 1$' <<<"$out" || { echo "  FAIL: decoy group leaked worker env"; fails=$((fails+1)); }

echo
echo "=== D. a dead group yields zero workers ==="
out=$(probe "$(printf 'VLLM_V41_EXPERT_DIET=3')" "999999" bash)
echo "$out" | sed 's/^/    /'
grep -q '^WORKERS 0$' <<<"$out" || { echo "  FAIL: dead group should yield 0 workers"; fails=$((fails+1)); }

echo
if [ "$fails" -eq 0 ]; then echo "PROBE SELFTEST PASSED"; exit 0; fi
echo "PROBE SELFTEST FAILED ($fails)"; exit 1
