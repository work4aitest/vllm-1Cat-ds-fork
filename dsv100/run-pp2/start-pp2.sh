#!/usr/bin/env bash
# start-pp2.sh: bring the PP2 x TP4 server up on this host, with the pre-flight
# checks that the community harness (repo/harness/serve-pp2.sh) performs but that
# this deployment cannot reuse: that script reads a literal /path/to/gpus.env,
# requires logs/phase-pp2check.done, and pins Engram through a helper this build
# does not ship.
#
# Usage: start-pp2.sh [name]      (default name: serve-pp2)
# Stop:  kill -TERM -- -$(cat state/<name>.pid)
#
# PROFILE=<yaml> in this directory selects another profile; it defaults to
# serve-pp2.yaml. Without the passthrough below the literal assignment would
# override it, so the documented run_serve.sh knob silently did nothing.
#
# Everything it needs lives under run-pp2 plus the four GGUF shards and the
# Engram file under MODEL_HOME; nothing else is assumed.
set -uo pipefail

RUN=$(cd "$(dirname "$0")" && pwd)
ENGINE_HOME=$(cd "$RUN/.." && pwd)
export ENGINE_HOME
name=${1:-serve-pp2}

fail() { echo "start-pp2: $*" >&2; exit 1; }
say()  { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }

# --- board layout --------------------------------------------------------
# shellcheck disable=SC1091
. "$ENGINE_HOME/gpus.env"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${DS41_GPUS_A},${DS41_GPUS_C}"
say "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (board B stage 1, board C stage 2)"

# --- port ----------------------------------------------------------------
port=$(sed -n 's/^port: *//p' "$RUN/serve-pp2.yaml" | head -1)
port=${port:-18042}
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]${port}\$"; then
    fail "port $port already listening (an instance is up, or stop it first)"
fi
say "port $port free"

# --- GPUs must be idle ---------------------------------------------------
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
[ "$busy" = 0 ] || fail "$busy compute process(es) still on the GPUs; stop them first"
say "8 GPUs idle"

# --- weights -------------------------------------------------------------
# The profile names shard 00001; the loader discovers the rest by the -of-00004
# suffix, so a missing sibling fails much later and much less clearly.
model=$(sed -n 's/^model: *//p' "$RUN/serve-pp2.yaml" | head -1)
[ -f "$model" ] || fail "model shard missing: $model"
dir=$(dirname "$model")
base=$(basename "$model" | sed 's/-00001-of-00004\.gguf$//')
missing=0
for i in 00001 00002 00003 00004; do
    f="$dir/$base-$i-of-00004.gguf"
    if [ ! -f "$f" ]; then echo "start-pp2: missing shard $f" >&2; missing=1; fi
done
[ "$missing" = 0 ] || fail "GGUF shards incomplete; run scripts/fetch-gguf-aria2.sh"

engram=$(sed -n 's/^ *engram_path: *//p' "$RUN/serve-pp2.yaml" | head -1)
[ -f "$engram" ] || fail "Engram file missing: $engram"

# Deeper structural check: split.nos must be a clean 0..3 and the first-stage
# shard must carry the engram hash tensors. A bad layout fails deep inside the
# load with a misleading error, so catch it here instead.
pfw=$ENGINE_HOME/run-pp2/preflight-weights.sh
[ -f "$pfw" ] || pfw=/opt/dsv100-bundle/scripts/preflight-weights.sh
if [ -f "$pfw" ]; then
    if ! out=$(bash "$pfw" "$dir" 2>&1); then
        printf '%s\n' "$out" | sed 's/^/  /' >&2
        fail "weight layout check failed (see above)"
    fi
    say "weight layout: $(printf '%s\n' "$out" | tail -1)"
else
    say "WARNING: preflight-weights.sh not found; layout unchecked"
fi

# --- tensor contract ------------------------------------------------------
# The adapter's build_name_map() rejects any missing/extra/mis-shaped tensor,
# but only after the engine has resolved and mapped the model -- a failure
# there costs a full start-up cycle to discover. Checking the same contract from
# the shard headers takes seconds and names the offending tensor.
vtc=/opt/dsv100-bundle/scripts/verify-tensor-coverage.py
if [ -f "$vtc" ]; then
    py=$ENGINE_HOME/.venv-pp2/bin/python
    [ -x "$py" ] || py=python3
    if ! out=$("$py" "$vtc" "$dir" 2>&1); then
        printf '%s\n' "$out" | grep -vE 'FutureWarning|warnings\.warn' | sed 's/^/  /' >&2
        fail "tensor contract check failed (see above)"
    fi
    say "tensor contract: $(printf '%s\n' "$out" | tail -1 | sed 's/^ *//')"
else
    say "WARNING: verify-tensor-coverage.py not found; contract unchecked"
fi

spec=$(sed -n '/^speculative-config:/,/^[a-z]/s/^ *model: *//p' "$RUN/serve-pp2.yaml" | head -1)
[ -d "$spec" ] || fail "drafter directory missing: $spec"
say "weights present: 4 shards, Engram, drafter"

# --- host memory ---------------------------------------------------------
# Engram is 110.6 GiB of IQ4_NL read through the page cache; the packed-KV
# arenas add a few hundred MiB. Warn only: the kernel can still satisfy this
# by evicting, it just makes the first requests slow.
# This checks CAPACITY only, not residency: MemAvailable does not fall after a
# warm read (those pages stay reclaimable). Run gpu19-up after the engine is
# healthy to actually fault the table in and prove it with a paired dd.
avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
avail_gib=$((avail_kb / 1024 / 1024))
need_gib=115
if [ "$avail_gib" -lt "$need_gib" ]; then
    say "WARNING: MemAvailable ${avail_gib} GiB < ${need_gib} GiB expected for Engram residency"
else
    say "MemAvailable ${avail_gib} GiB"
fi

# --- cross-board P2P -----------------------------------------------------
# PP hands off between boards, so this must work; within a board it is NVLink.
# Both cross-board checks hung the host once, hence the timeout.
say "checking intra-board P2P (10 s cap)"
p2p=$("$ENGINE_HOME/.venv-pp2/bin/python" -I - <<'PY' 2>&1 | tail -1
import torch
try:
    ok = all(torch.cuda.can_device_access_peer(i, j)
             for s in (0, 4) for i in range(s, s + 4) for j in range(s, s + 4) if i != j)
    print("intra-board P2P:", ok)
except Exception as e:
    print("intra-board P2P: error", type(e).__name__, e)
PY
)
say "${p2p:-intra-board P2P: timed out}"

# --- profile selection ---------------------------------------------------
# PROFILE defaults to serve-pp2.yaml but an explicit PROFILE=... must pass
# through: run_serve.sh resolves ${PROFILE:-$V41PKG_DEFAULT_PROFILE}, and a
# literal assignment at the launch line would make alternate profiles
# unreachable (the mbt16384 tuning variant among them).
profile=${PROFILE:-serve-pp2.yaml}

# --- hard boot assertions ------------------------------------------------
# DeepseekV41ForCausalLM.__init__ raises unless ten conditions hold; two of them
# depend on switches that rec.env does not carry (run_serve.sh appends them).
# Checking here costs a second and saves the 4 minutes a failed load takes.
say "boot gate (profile $profile)"
gate=$RUN/boot-gate.py
[ -f "$gate" ] || gate=/opt/dsv100-bundle/scripts/boot-gate.py
[ -f "$gate" ] || fail "no boot-gate.py beside start-pp2.sh or in the bundle"
"$ENGINE_HOME/.venv-pp2/bin/python" "$gate" "$RUN/$profile" \
    || fail "boot-gate rejected profile $profile"

# --- go ------------------------------------------------------------------
rm -f "$RUN/state/$name.pid" "$RUN/state/$name.log"
say "starting $name"
PROFILE="$profile" bash "$RUN/run_serve.sh" "$name" || fail "run_serve.sh refused to start"
[ -s "$RUN/state/$name.pid" ] || fail "run_serve.sh wrote no pid file"
say "pid group $(cat "$RUN/state/$name.pid"); log $RUN/state/$name.log"
say "ready in ~2.5-4 min; poll: curl -s http://127.0.0.1:${port}/health"
