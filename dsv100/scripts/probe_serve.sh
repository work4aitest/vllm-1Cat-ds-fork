#!/usr/bin/env bash
# One-shot boot probe for path A (VLLM_V41_MULTI_SEQ=1 on the V1 model runner).
# Mirrors run_serve.sh, but takes its switch set from /tmp/rec.conc.env and its
# profile from /tmp/serve-conc.yaml. Touches no persistent configuration.
# Stop with: kill -TERM -- -$(cat /opt/dsv100-engine/run-pp2/state/probe-conc.pid)
set -uo pipefail
RUN=/opt/dsv100-engine/run-pp2
source "$RUN/env.sh" || exit 1
. /tmp/rec.conc.env || { echo "probe_serve.sh: /tmp/rec.conc.env failed" >&2; exit 1; }
name=probe-conc
export VLLM_V41_DOWN_ROWS=1 VLLM_V41_SESSION_PREFIX=1 VLLM_V41_PACKED_KV=1 VLLM_V41_INDEX_TILE_MB=32
if [ "$V41PKG_PP" = 1 ] || [ "${V41_PP2_ASYNC:-0}" = 1 ]; then export VLLM_V41_ASYNC=1; else unset VLLM_V41_ASYNC; fi
echo "probe: VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-<unset>} VLLM_V41_MULTI_SEQ=${VLLM_V41_MULTI_SEQ:-<unset>} VLLM_V41_PP_KEEP_BATCH=${VLLM_V41_PP_KEEP_BATCH:-<unset>}"
setsid "$PY" -m vllm.entrypoints.openai.api_server --config /tmp/serve-conc.yaml > "$RUN/state/$name.log" 2>&1 < /dev/null &
echo $! > "$RUN/state/$name.pid"
echo "probe pid/pgid $(cat "$RUN/state/$name.pid"), log $RUN/state/$name.log"
