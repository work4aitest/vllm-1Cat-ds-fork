#!/usr/bin/env bash
# start-qwen38-gpu18.sh: manage Qwen3.8-Flash-Next-NVFP4 (1Cat-vLLM SM70, TP4 + MTP4) on gpu18.
#
# Uses GPUs 0-3 (Board 1 NVLink-interconnected V100-SXM2-32GB), leaving GPU 7 for
# Inkling-2-Mini (and avoiding hardware-faulty GPU 5).
#
# Verified SM70 NVFP4 profile:
#   - Model: RadixArk/Qwen3.8-Flash-Next-NVFP4 (125B MoE, 256K context)
#   - Parallelism: TP4 / PP1 on GPUs 0,1,2,3 (NVLink)
#   - Precision: FP16 activations/KV, ModelOpt NVFP4 experts via TurboMind W4A16
#   - PLE: hybrid pinned-host + disk-mmap offload
#   - Speculative decoding: native MTP4 (bundled in checkpoint)
#   - Mode: --language-model-only (required by SM70 Qwen4Exp route)
#   - Loopback only (127.0.0.1:18045); forward with gpu18-qwen38-tunnel -> localhost:18045.
#
# Usage:
#   ./start-qwen38-gpu18.sh [start|stop|restart|status]

set -euo pipefail

ACTION="${1:-start}"

ENGINE_DIR="${ENGINE_DIR:-/opt/dsv100-engine}"
PY="${PY:-${ENGINE_DIR}/.venv-pp2/bin/python}"
MODEL="${MODEL:-${ENGINE_DIR}/models/Qwen3.8-Flash-Next-NVFP4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18045}"
ALIAS="${ALIAS:-qwen3.8-flash-next}"
GPUS="${GPUS:-0,1,2,3}"
MAX_LEN="${MAX_LEN:-131072}"
MAX_SEQS="${MAX_SEQS:-4}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
GPU_UTIL="${GPU_UTIL:-0.95}"
MTP_TOKENS="${MTP_TOKENS:-4}"

STATE_DIR="${STATE_DIR:-${ENGINE_DIR}/state}"
CACHE_DIR="${CACHE_DIR:-${ENGINE_DIR}/cache-qwen38}"
PID_FILE="${STATE_DIR}/qwen38-${PORT}.pid"
LOG_FILE="${STATE_DIR}/qwen38-${PORT}.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPUS}}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="${CUDA_HOME}/bin:${ENGINE_DIR}/.venv-pp2/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="7.0"
export OMP_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export XDG_CACHE_HOME="${CACHE_DIR}"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/inductor"
export VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"

# SM70 Qwen3.8-Flash-Next NVFP4 + MTP4 production switches
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLE_CPU_OFFLOAD=1
export VLLM_PLE_DISK_OFFLOAD=1
export VLLM_PLE_DISK_OFFLOAD_NUM_THREADS=32
export VLLM_PLE_OFFLOAD_READY_TIMEOUT=600
export VLLM_SM70_QWEN38_HYBRID_PLE=1
export VLLM_SM70_FLASH_ATTN_V100=1
export VLLM_SM70_NVFP4_TURBOMIND=1
export VLLM_SM70_TP4_PUSH_ALLREDUCE=1
export VLLM_SM70_TP4_PUSH_ALLREDUCE_SUM2_M1=1
export VLLM_SM70_MOE_ADD_ALLREDUCE=1
export VLLM_SM70_QWEN38_FP16_GEMV=1
export VLLM_SM70_QWEN38_FUSED_HC_FP16=1
export VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16=1
export VLLM_SM70_QWEN38_ROUTER_TOPK=1
export VLLM_SM70_QSA_GROUPED_PAGE4=1
export VLLM_SM70_QSA_INDEXER_CUBLAS=1
export VLLM_SM70_QSA_XQA_PAGE4=1
export VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL=1
export VLLM_SM70_NVFP4_QWEN38_MOE_FAST_PREFILL=1
export VLLM_SM70_NVFP4_QWEN38_MOE_FUSED_SWIGLU_PREFILL=1
export VLLM_SM70_NVFP4_QWEN38_MOE_INDEXED_PREFILL=1
export VLLM_SM70_NVFP4_QWEN38_MOE_QPN_M1_DECODE=1
export VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP=1
export VLLM_SM70_QWEN3NEXT_SHARED_GATE_FUSION=1
export VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1
export VLLM_SM70_FLA_RECURRENT_SCHEDULE=1
export VLLM_SM70_GDN_DECODE_FLASHQLA=1
export VLLM_ENGINE_READY_TIMEOUT_S=1200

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
    pgrep -f "vllm.*--port ${PORT}(\\b|$)" | head -n 1 || true
}

cmd_status() {
    local pid=""
    if is_running; then
        pid=$(cat "$PID_FILE")
    else
        pid=$(find_existing_pid)
    fi
    if [ -n "$pid" ]; then
        local code
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://${HOST}:${PORT}/health" 2>/dev/null || echo "000")
        echo "running (pid=${pid}, port=${PORT}, gpus=${CUDA_VISIBLE_DEVICES}, http=${code})"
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
    echo "stopping Qwen3.8 vLLM pid=${pid} ..."
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$PID_FILE"
            echo "stopped"
            return 0
        fi
        sleep 1
    done
    echo "force-killing pid=${pid} ..."
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "killed"
}

cmd_start() {
    mkdir -p "$STATE_DIR" "$CACHE_DIR"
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

    [ -x "$PY" ] || { echo "error: missing python $PY" >&2; exit 1; }
    [ -f "${MODEL}/config.json" ] || { echo "error: missing model $MODEL" >&2; exit 1; }

    local spec_args=()
    if [ "${MTP_TOKENS}" -gt 0 ]; then
        spec_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
    fi

    echo "starting Qwen3.8-Flash-Next on ${HOST}:${PORT} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, max_len=${MAX_LEN}, mtp=${MTP_TOKENS}) ..."
    setsid nohup "$PY" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" \
        --served-model-name "$ALIAS" \
        --host "$HOST" \
        --port "$PORT" \
        --tensor-parallel-size 4 \
        --dtype half \
        --quantization modelopt \
        --kv-cache-dtype float16 \
        --max-model-len "$MAX_LEN" \
        --max-num-batched-tokens "$MAX_BATCHED" \
        --max-num-seqs "$MAX_SEQS" \
        --gpu-memory-utilization "$GPU_UTIL" \
        --language-model-only \
        --enable-prefix-caching \
        --enable-chunked-prefill \
        --mamba-cache-mode align \
        --mamba-cache-dtype float16 \
        --mamba-ssm-cache-dtype auto \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --reasoning-parser qwen3 \
        "${spec_args[@]}" \
        >> "$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    echo "$pid" > "$PID_FILE"

    for i in $(seq 1 180); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "error: vLLM exited early; tail of ${LOG_FILE}:" >&2
            tail -n 40 "$LOG_FILE" >&2 || true
            rm -f "$PID_FILE"
            exit 1
        fi
        local code
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://${HOST}:${PORT}/health" 2>/dev/null || echo "000")
        if [ "$code" = "200" ]; then
            echo "ready: http://${HOST}:${PORT} (pid=${pid}, alias=${ALIAS}, gpus=${CUDA_VISIBLE_DEVICES})"
            return 0
        fi
        [ $((i % 15)) -eq 0 ] && echo "  waiting for /health (${i}x5s, last=${code}) ..."
        sleep 5
    done
    echo "error: timed out waiting for /health after 900s (pid=${pid}); see ${LOG_FILE}" >&2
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
