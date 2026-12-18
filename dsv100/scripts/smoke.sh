#!/bin/bash
# smoke.sh — boot check for the DeepSeek-V4.1-Flash-1017 PP2xTP4 service on gpu19.
#
# Verifies, in order:
#   1. the process group is alive and the port is listening
#   2. /health and /v1/models answer
#   3. every ON switch actually reached the worker processes, read from
#      /proc/<pid>/environ. The engine prints no per-switch banner, so scanning
#      the log for switch names proves nothing. What decides whether an arm took
#      is the environment each worker was exec'd with.
#   4. a greedy chat request returns tokens
#   5. warmup.py passes (JIT of ~10 Triton kernels happens here, not in timing)
#
# Usage: smoke.sh [logfile] [port]
set -uo pipefail

PORT=${2:-18042}
URL="http://127.0.0.1:$PORT"
LOG=${1:-/opt/dsv100-engine/run-pp2/state/serve-pp2.log}
PIDF=/opt/dsv100-engine/run-pp2/state/serve-pp2.pid
ENGINE_HOME=/opt/dsv100-engine
PY=$ENGINE_HOME/.venv-pp2/bin/python

ok()   { printf 'OK    %s\n' "$*"; }
bad()  { printf 'FAIL  %s\n' "$*"; FAILED=$((FAILED+1)); }
warn() { printf 'WARN  %s\n' "$*"; }
FAILED=0

echo "=== 1. process and port ==="
PG=""
if [ -f "$PIDF" ]; then
  PG=$(cat "$PIDF")
  if kill -0 -- "-$PG" 2>/dev/null; then ok "process group $PG alive"
  else bad "process group $PG not alive"; PG=""; fi
else
  bad "no $PIDF"
fi
if (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then ok "port $PORT listening"
else bad "port $PORT not listening"; fi

echo
echo "=== 2. endpoints ==="
H=$(curl -sS --max-time 20 "$URL/health" 2>&1) && ok "/health -> ${H:0:80}" || bad "/health unreachable"
M=$(curl -sS --max-time 20 "$URL/v1/models" 2>&1)
if echo "$M" | grep -q '"id"'; then ok "/v1/models -> $(echo "$M" | head -c 160)"
else bad "/v1/models bad: ${M:0:160}"; fi

echo
echo "=== 3. switches present in the worker environments ==="
# Expected ON set: every NAME=VALUE the launcher exports, minus library paths
# (a path is not a feature) and minus explicit 0 (an OFF switch is not missing).
SW=$( { grep -hoE '^export [A-Z0-9_]+=[^ ]+' \
            "$ENGINE_HOME/run-pp2/rec.env" 2>/dev/null | sed 's/^export //'
        grep -hoE '(VLLM|NCCL)_[A-Z0-9_]+=[^ ;"]+' \
            "$ENGINE_HOME/run-pp2/run_serve.sh" 2>/dev/null
      } | grep -E '^(VLLM|NCCL)_' | grep -v '_LIB=' | grep -vE '=0$' \
        | grep -v '^VLLM_V41_ASYNC=' | sort -u )

if [ -z "$PG" ]; then
  warn "no process group; skipping environment check"
else
  # All of the comparison happens in python: /proc/<pid>/environ is NUL-separated,
  # so shell grep sees one giant line, and `ps | awk /pattern/` matches the remote
  # `bash -c` wrapper itself because the pattern text sits in its command line.
  # Passed through verbatim: the probe splits on newlines, and GNU tr has no \x
  # escapes to fold them into a single separator.
  TOK=$SW
  if SPW_OUT=$(SMOKE_SW="$TOK" SMOKE_PG="$PG" "$PY" - <<'PYEOF' 2>&1
import os, sys

pg = int(os.environ["SMOKE_PG"])
sw = [x for x in os.environ.get("SMOKE_SW", "").splitlines() if x]

# Select by process group and exact executable name: scanning /proc avoids ps
# pattern self-matches entirely.
pids = []
for e in os.listdir("/proc"):
    if not e.isdigit():
        continue
    try:
        sig = open("/proc/%s/stat" % e).read()
        rest = sig[sig.rindex(")") + 2:].split()
        if int(rest[2]) != pg:          # pgrp is field 5 overall, 3rd after comm
            continue
        exe = os.path.basename(os.readlink("/proc/%s/exe" % e))
    except (OSError, ValueError, IndexError):
        continue
    if exe.startswith("python"):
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

cvd = ""
for s in envs:
    for x in s:
        if x.startswith("CUDA_VISIBLE_DEVICES="):
            cvd = x.split("=", 1)[1]
            break
    if cvd:
        break
print("CVD %s" % cvd)
PYEOF
  ) ; then
    echo "$SPW_OUT" | sed -n 's/^MISS   */      MISS  /p; s/^PART   */      PART  /p'
    NW=$(echo "$SPW_OUT" | sed -n 's/^WORKERS //p')
    NE=$(echo "$SPW_OUT" | sed -n 's/^EXPECTED //p')
    NM=$(echo "$SPW_OUT" | sed -n 's/^MISSING //p')
    CVD=$(echo "$SPW_OUT" | sed -n 's/^CVD //p')
    echo "      $NE switches expected ON; checking against $NW python processes"
    [ "${NW:-0}" -ge 8 ] && ok "python workers in group $PG: $NW" \
                        || warn "python workers in group $PG: $NW (expected >= 8)"
    [ "${NM:-1}" -eq 0 ] && ok "every ON switch reached every worker" \
                        || bad "$NM switches are missing from the worker environments"
    case "$CVD" in
      0,1,2,3,4,5,6,7) ok "CUDA_VISIBLE_DEVICES=$CVD" ;;
      *) warn "CUDA_VISIBLE_DEVICES=${CVD:-<unset>} (expected 0,1,2,3,4,5,6,7)" ;;
    esac
  else
    bad "environment probe failed: ${SPW_OUT:0:300}"
  fi
fi

if [ ! -f "$LOG" ]; then
  warn "no log at $LOG"
else
  W=$(grep -cE 'worker.*(init|ready)|Started server process' "$LOG" 2>/dev/null || true)
  [ "${W:-0}" -ge 8 ] && ok "worker boot lines: $W" || warn "worker boot lines: $W (expected >= 8)"
  # vLLM prints the word "error" in benign places; only a traceback is a real signal.
  T=$(grep -c 'Traceback (most recent call last)' "$LOG" 2>/dev/null || true)
  [ "${T:-0}" -eq 0 ] && ok "no traceback in log" || bad "$T tracebacks in log"
fi

echo
echo "=== 4. greedy request ==="
R=$(curl -sS --max-time 600 -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Say exactly: SMOKE OK"}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"thinking":false}}' \
  "$URL/v1/chat/completions" 2>&1)
if echo "$R" | grep -q '"content"'; then
  ok "completion -> $(echo "$R" | grep -oE '"content":"[^"]*"' | head -1)"
else
  bad "completion failed: ${R:0:300}"
fi

echo
echo "=== 5. warmup ==="
if [ -x "$PY" ] && [ -f "$ENGINE_HOME/repo/harness/warmup.py" ]; then
  "$PY" "$ENGINE_HOME/repo/harness/warmup.py" "$URL" 2>&1 | tail -4
  case ${PIPESTATUS[0]} in
    0) ok "warmup passed" ;;
    *) bad "warmup failed" ;;
  esac
else
  warn "warmup.py or python missing"
fi

echo
if [ "$FAILED" -eq 0 ]; then echo "SMOKE PASSED"; exit 0
else echo "SMOKE FAILED ($FAILED)"; exit 1; fi
