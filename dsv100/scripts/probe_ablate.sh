#!/usr/bin/env bash
# Ablation boot for the T07 landing decision.
# Each variant boots the production switch set with exactly one axis moved, so
# the 9.7% single-request loss can be attributed instead of guessed at.
#
# usage: probe_ablate.sh <variant>
#   mrv2-on-ms3   VLLM_USE_V2_MODEL_RUNNER=1 VLLM_V41_MULTI_SEQ=1 max-num-seqs: 3
#                 -> can MRV2 and the slot table coexist? (decides the trade)
#   mrv2-off-ms1  VLLM_USE_V2_MODEL_RUNNER=0 VLLM_V41_MULTI_SEQ unset max-num-seqs: 1
#                 -> the V1 runner alone, no slots: isolates MRV2 from MULTI_SEQ
set -uo pipefail
RUN=/opt/dsv100-engine/run-pp2
variant=${1:?usage: probe_ablate.sh <variant>}
source "$RUN/env.sh" || exit 1

case "$variant" in
  mrv2-on-ms3)
    . /tmp/rec.conc.noskip.env || exit 1
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_V41_MULTI_SEQ=1
    sed "s/^max-num-seqs: 1$/max-num-seqs: 3/" "$RUN/serve-pp2.yaml" > /tmp/ablate.yaml
    ;;
  mrv2-off-ms1)
    . /tmp/rec.conc.noskip.env || exit 1
    export VLLM_USE_V2_MODEL_RUNNER=0
    unset VLLM_V41_MULTI_SEQ
    sed "s/^max-num-seqs: 3$/max-num-seqs: 1/" "$RUN/serve-pp2.yaml" > /tmp/ablate.yaml
    ;;
  *) echo "unknown variant $variant" >&2; exit 2 ;;
esac

# The serving set run_serve.sh always adds.
export VLLM_V41_DOWN_ROWS=1 VLLM_V41_SESSION_PREFIX=1 VLLM_V41_PACKED_KV=1 VLLM_V41_INDEX_TILE_MB=32
if [ "$V41PKG_PP" = 1 ] || [ "${V41_PP2_ASYNC:-0}" = 1 ]; then
  export VLLM_V41_ASYNC=1
else
  unset VLLM_V41_ASYNC
fi

name=probe-ablate
echo "ablate[$variant]: MRV2=${VLLM_USE_V2_MODEL_RUNNER:-unset} MULTI_SEQ=${VLLM_V41_MULTI_SEQ:-unset} yaml=$(grep -n '^max-num-seqs' /tmp/ablate.yaml)"
setsid "$PY" -m vllm.entrypoints.openai.api_server --config /tmp/ablate.yaml \
  > "$RUN/state/$name.log" 2>&1 < /dev/null &
echo $! > "$RUN/state/$name.pid"
echo "ablate pid/pgid $(cat "$RUN/state/$name.pid"), log $RUN/state/$name.log"
