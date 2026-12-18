#!/usr/bin/env bash
# llama.cpp server for Inkling-2-Mini (default) / Inkling-2-Small.
# All knobs are env-overridable so the same image serves either model.
set -euo pipefail

BIN=/opt/dsv100-engine/llama.cpp/build/bin/llama-server
MODEL=${MODEL:-/opt/dsv100-models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf}
MMPROJ=${MMPROJ:-/opt/dsv100-models/inkling-2-mini/mmproj-Inkling-2-Mini-BF16.gguf}
ALIAS=${ALIAS:-inkling-2-mini}
PORT=${PORT:-18043}
CTX=${CTX:-131072}
NP=${NP:-2}
NGL=${NGL:-99}
TS=${TS:-}
MMDEV=${MMDEV:-}
THREADS=${THREADS:-24}
SPLIT_MODE=${SPLIT_MODE:-layer}

args=(
  -m "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --alias "$ALIAS"
  -c "$CTX" -np "$NP" -ngl "$NGL" -sm "$SPLIT_MODE"
  -t "$THREADS" --no-mmap
)
[ -n "$TS" ] && args+=(-ts "$TS")
[ -f "$MMPROJ" ] && args+=(--mmproj "$MMPROJ")
[ -n "$MMDEV" ] && args+=(--mmdev "$MMDEV")

echo "dsv100-llama: $BIN ${args[*]}" >&2
exec "$BIN" "${args[@]}" "$@"
