#!/usr/bin/env bash
# start-inkling2-mini-gpu18.sh: manage the Inkling-2-Mini llama-server on gpu18 (single V100-SXM2-32GB).
#
# Defaults to GPU 7 (PCI bus ID, avoiding GPUs 0-3 reserved for NVLink TP4 Qwen3.8-Flash-Next
# and avoiding hardware-faulty GPU 5).
#
# Verified profile:
#   - Model: Inkling-2-Mini-IQ4_NL.gguf (17.6 GB, ggml-org)
#   - Vision: mmproj-Inkling-2-Mini-BF16.gguf (642 MB)
#   - Speculative decoding: dspark-Inkling-2-Mini-Q8_0.gguf (--spec-type draft-dspark --spec-draft-n-max 2)
#   - Context: 128K total (-c 131072), 2 concurrent slots (-np 2), Q8_0 KV cache, Flash Attention on
#   - Loopback only (127.0.0.1:18043); forward with gpu18-tunnel -> localhost:18044.
#
# Usage:
#   ./start-inkling2-mini-gpu18.sh [start|stop|restart|status]
#
# Optional overrides:
#   GPU_ID=7 PORT=18043 CTX=131072 NP=2 SPEC_MAX=2 THREADS=16

set -euo pipefail

ACTION="${1:-start}"

ENGINE_DIR="${ENGINE_DIR:-/opt/dsv100-engine}"
BIN="${BIN:-${ENGINE_DIR}/llama.cpp/build/bin/llama-server}"
MODEL_DIR="${MODEL_DIR:-${ENGINE_DIR}/models/inkling-2-mini}"
MODEL="${MODEL:-${MODEL_DIR}/Inkling-2-Mini-IQ4_NL.gguf}"
MMPROJ="${MMPROJ:-${MODEL_DIR}/mmproj-Inkling-2-Mini-BF16.gguf}"
DRAFT="${DRAFT:-${MODEL_DIR}/dspark-Inkling-2-Mini-Q8_0.gguf}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18043}"
ALIAS="${ALIAS:-inkling-2-mini}"
GPU_ID="${GPU_ID:-7}"
CTX="${CTX:-131072}"
NP="${NP:-2}"
SPEC_MAX="${SPEC_MAX:-2}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-512}"
THREADS="${THREADS:-16}"

STATE_DIR="${STATE_DIR:-${ENGINE_DIR}/state}"
PID_FILE="${STATE_DIR}/inkling2-mini-${PORT}.pid"
LOG_FILE="${STATE_DIR}/inkling2-mini-${PORT}.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

is_running() {
    if [ -f "$PID_FILE" ]; then
        local pid
        pid=$(cat "$PID_FILE" 2>/dev/null || true)
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

find_existing_pid() {
    pgrep -f "llama-server.*--port ${PORT}(\\b|$)" | head -n 1 || true
}

cmd_status() {
    local pid=""
    if is_running; then
        pid=$(cat "$PID_FILE")
    else
        pid=$(find_existing_pid)
    fi
    if [ -n "$pid" ]; then
        local health
        health=$(curl -sS --max-time 3 "http://${HOST}:${PORT}/health" 2>/dev/null || echo "unreachable")
        echo "running (pid=${pid}, port=${PORT}, gpu=${CUDA_VISIBLE_DEVICES}, health=${health})"
        return 0
    else
        echo "stopped (port=${PORT})"
        return 1
    fi
}

cmd_stop() {
    local pid=""
    if is_running; then
        pid=$(cat "$PID_FILE")
    else
        pid=$(find_existing_pid)
    fi
    if [ -z "$pid" ]; then
        rm -f "$PID_FILE"
        echo "already stopped (port=${PORT})"
        return 0
    fi
    echo "stopping llama-server pid=${pid} ..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$PID_FILE"
            echo "stopped"
            return 0
        fi
        sleep 1
    done
    echo "force-killing pid=${pid} ..."
    kill -KILL "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "killed"
}

cmd_start() {
    mkdir -p "$STATE_DIR"
    local existing=""
    if is_running; then
        existing=$(cat "$PID_FILE")
    else
        existing=$(find_existing_pid)
    fi
    if [ -n "$existing" ]; then
        echo "$existing" > "$PID_FILE"
        echo "already running (pid=${existing}, port=${PORT})"
        cmd_status
        return 0
    fi

    [ -x "$BIN" ] || { echo "error: missing binary $BIN" >&2; exit 1; }
    [ -f "$MODEL" ] || { echo "error: missing model $MODEL" >&2; exit 1; }
    [ -f "$MMPROJ" ] || { echo "error: missing mmproj $MMPROJ" >&2; exit 1; }
    [ -f "$DRAFT" ] || { echo "error: missing draft $DRAFT" >&2; exit 1; }

    echo "starting Inkling-2-Mini on ${HOST}:${PORT} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, ctx=${CTX}, np=${NP}, dspark_max=${SPEC_MAX}) ..."
    setsid nohup "$BIN" \
        -m "$MODEL" \
        --mmproj "$MMPROJ" \
        --model-draft "$DRAFT" \
        --spec-type draft-dspark \
        --spec-draft-n-max "$SPEC_MAX" \
        --n-gpu-layers-draft 99 \
        -ngl 99 \
        -fa on \
        -ctk q8_0 \
        -ctv q8_0 \
        -c "$CTX" \
        -np "$NP" \
        -b "$BATCH" \
        -ub "$UBATCH" \
        -t "$THREADS" \
        --temp 1.0 \
        --top-p 1.0 \
        --top-k 0 \
        --min-p 0.0 \
        --host "$HOST" \
        --port "$PORT" \
        --alias "$ALIAS" \
        >> "$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    echo "$pid" > "$PID_FILE"

    for i in $(seq 1 120); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "error: llama-server exited early; tail of ${LOG_FILE}:" >&2
            tail -n 30 "$LOG_FILE" >&2 || true
            rm -f "$PID_FILE"
            exit 1
        fi
        if curl -sf --max-time 2 "http://${HOST}:${PORT}/health" | grep -q '"ok"'; then
            echo "ready: http://${HOST}:${PORT} (pid=${pid}, alias=${ALIAS}, gpu=${CUDA_VISIBLE_DEVICES})"
            return 0
        fi
        [ $((i % 15)) -eq 0 ] && echo "  waiting for /health (${i}s) ..."
        sleep 1
    done
    echo "error: timed out waiting for /health after 120s (pid=${pid}); see ${LOG_FILE}" >&2
    exit 1
}

case "$ACTION" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_stop && cmd_start ;;
    status)  cmd_status ;;
    *)
        echo "usage: $0 [start|stop|restart|status]" >&2
        exit 2
        ;;
esac
