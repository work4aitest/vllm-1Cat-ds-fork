#!/usr/bin/env bash
# start-inkling2-gpu18.sh: manage the Inkling-2-Small llama-server on gpu18 (7x V100-SXM2-32GB).
#
# GPU 5 (PCI bus) on gpu18 has a hardware ECC/Xid failure and is excluded via
# CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0,1,2,3,4,6,7.
#
# Verified default profile ("layer"):
#   - 128K context (-c 131072), 2 concurrent slots (-np 2), Q8_0 KV cache
#   - 42/48 layers on 7x V100 (-ngl 42 -sm layer -ts 5,7,6,7,6,5,5), 6 layers on CPU
#   - Vision projector on CUDA6 (-mmdev CUDA6, 658 MB F16)
#   - Loopback only (127.0.0.1:18043); forward with gpu18-tunnel -> localhost:18044.
#
# Usage:
#   ./start-inkling2-gpu18.sh [start|stop|restart|status]
#
# Optional overrides:
#   PORT=18043 CTX=131072 NP=2 NGL=42 TS=5,7,6,7,6,5,5 MMDEV=CUDA6 THREADS=24

set -euo pipefail

ACTION="${1:-start}"

ENGINE_DIR="${ENGINE_DIR:-/opt/dsv100-engine}"
BIN="${BIN:-${ENGINE_DIR}/llama.cpp/build/bin/llama-server}"
MODEL="${MODEL:-${ENGINE_DIR}/models/UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00001-of-00006.gguf}"
MMPROJ="${MMPROJ:-${ENGINE_DIR}/models/mmproj-F16.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18043}"
ALIAS="${ALIAS:-inkling-2-small}"
CTX="${CTX:-131072}"
NP="${NP:-2}"
NGL="${NGL:-42}"
TS="${TS:-5,7,6,7,6,5,5}"
MMDEV="${MMDEV:-CUDA6}"
BATCH="${BATCH:-256}"
UBATCH="${UBATCH:-64}"
THREADS="${THREADS:-24}"

STATE_DIR="${STATE_DIR:-${ENGINE_DIR}/state}"
PID_FILE="${STATE_DIR}/inkling2-${PORT}.pid"
LOG_FILE="${STATE_DIR}/inkling2-${PORT}.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,6,7}"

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
        echo "running (pid=${pid}, port=${PORT}, health=${health})"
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

    echo "starting Inkling-2-Small on ${HOST}:${PORT} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, ngl=${NGL}, ctx=${CTX}, np=${NP}) ..."
    setsid nohup "$BIN" \
        -m "$MODEL" \
        --mmproj "$MMPROJ" \
        -mmdev "$MMDEV" \
        -ngl "$NGL" \
        -sm layer \
        -ts "$TS" \
        -fa on \
        -ctk q8_0 \
        -ctv q8_0 \
        -c "$CTX" \
        -np "$NP" \
        -b "$BATCH" \
        -ub "$UBATCH" \
        -t "$THREADS" \
        --host "$HOST" \
        --port "$PORT" \
        --alias "$ALIAS" \
        >> "$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    echo "$pid" > "$PID_FILE"

    for i in $(seq 1 180); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "error: llama-server exited early; tail of ${LOG_FILE}:" >&2
            tail -n 30 "$LOG_FILE" >&2 || true
            rm -f "$PID_FILE"
            exit 1
        fi
        if curl -sf --max-time 2 "http://${HOST}:${PORT}/health" | grep -q '"ok"'; then
            echo "ready: http://${HOST}:${PORT} (pid=${pid}, alias=${ALIAS})"
            return 0
        fi
        [ $((i % 15)) -eq 0 ] && echo "  waiting for /health (${i}s) ..."
        sleep 1
    done
    echo "error: timed out waiting for /health after 180s (pid=${pid}); see ${LOG_FILE}" >&2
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
