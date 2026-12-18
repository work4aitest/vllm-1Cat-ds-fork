#!/usr/bin/env bash
# One-shot boot probe for path A with synchronous kernel launches, so a kernel
# that faults reports at its own launch site instead of at the next D2H sync.
set -uo pipefail
RUN=/opt/dsv100-engine/run-pp2
source "$RUN/env.sh" || exit 1
. /tmp/rec.conc.noskip.env || { echo "probe_serve_blocking.sh: env failed" >&2; exit 1; }
name=probe-blocking
export VLLM_V41_DOWN_ROWS=1 VLLM_V41_SESSION_PREFIX=1 VLLM_V41_PACKED_KV=1 VLLM_V41_INDEX_TILE_MB=32
export CUDA_LAUNCH_BLOCKING=1
if [ "$V41PKG_PP" = 1 ] || [ "${V41_PP2_ASYNC:-0}" = 1 ]; then export VLLM_V41_ASYNC=1; else unset VLLM_V41_ASYNC; fi
echo "probe: V2_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-<unset>} MULTI_SEQ=${VLLM_V41_MULTI_SEQ:-<unset>} SKIP=${VLLM_V41_PREFILL_SKIP_ROWS:-<unset>} LAUNCH_BLOCKING=1"
setsid "$PY" -m vllm.entrypoints.openai.api_server --config /tmp/serve-conc.yaml > "$RUN/state/$name.log" 2>&1 < /dev/null &
echo $! > "$RUN/state/$name.pid"
echo "probe pid/pgid $(cat "$RUN/state/$name.pid"), log $RUN/state/$name.log"
