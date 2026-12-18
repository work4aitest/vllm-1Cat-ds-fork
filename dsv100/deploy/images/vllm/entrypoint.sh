#!/usr/bin/env bash
# In-container entrypoint for the custom 1Cat-vLLM (DeepSeek V4.1 / Qwen3.8) stack.
# Mirrors run_serve.sh but stays in the foreground (a container must not exit
# after backgrounding the server).
set -euo pipefail

RUN=/opt/dsv100-engine/run-pp2
# shellcheck disable=SC1091
source "$RUN/env.sh"
if [ -f "$RUN/rec.env" ]; then
    # shellcheck disable=SC1091
    . "$RUN/rec.env"
fi
export VLLM_V41_DOWN_ROWS=1 VLLM_V41_SESSION_PREFIX=1 VLLM_V41_PACKED_KV=1 VLLM_V41_INDEX_TILE_MB=32
if [ "$V41PKG_PP" = 1 ] || [ "${V41_PP2_ASYNC:-0}" = 1 ]; then export VLLM_V41_ASYNC=1; else unset VLLM_V41_ASYNC; fi

cd "$RUN"
exec "$PY" -m vllm.entrypoints.openai.api_server --config "$RUN/${PROFILE:-$V41PKG_DEFAULT_PROFILE}" "$@"
