#!/usr/bin/env bash
# rollback-t07.sh: return the server to the MRV2 production configuration that
# was measured before T07, and restart it.
#
# Why a script rather than two edits: the T07 pair is atomic. MRV2 and the slot
# table are mutually exclusive (vllm raises "VLLM_V41_MULTI_SEQ=1 does not
# support: the V2 model runner"), so restoring only one of the two knobs leaves
# a server that cannot boot. Every write here happens before the restart, and
# the restart is not attempted unless all three landed.
#
# The engine source fixes are NOT reverted: both are inert under MRV2.
#   * V41SchedulerMultiSeq.can_run is only reached through the slot table.
#   * The scheduler.py invariant assert is guarded by
#     `if self.v41_multi_seq is not None`.
# Reverting them would discard a correct fix for a crash that MRV2 can also hit.
#
# usage: rollback-t07.sh [--check]
#   no argument: restore the files, restart the server, wait for health=200
#   --check:     report what would change and whether the backups exist; writes nothing
set -uo pipefail
RUN=$(cd "$(dirname "$0")" && pwd)
BACKUP=${BACKUP:-$RUN/state/backup}
TS=${TS:-20261124-084732}

say() { printf '%s\n' "$*"; }
die() { printf 'rollback-t07.sh: %s\n' "$*" >&2; exit 1; }

[ -f "$BACKUP/rec.env.$TS" ] || die "no rec.env backup at $BACKUP/rec.env.$TS"
[ -f "$BACKUP/serve-pp2.yaml.$TS" ] || die "no serve-pp2.yaml backup at $BACKUP/serve-pp2.yaml.$TS"

# --check validates without writing. A dry run that wrote files would be a trap:
# the only reason to run this script is to roll back, so inspecting it must not
# change the server.
if [ "${1:-}" = "--check" ]; then
  say "backups present: $BACKUP/rec.env.$TS, $BACKUP/serve-pp2.yaml.$TS"
  say "would restore: MRV2=1 ($(grep -c '^export VLLM_USE_V2_MODEL_RUNNER=1' "$BACKUP/rec.env.$TS") line), MULTI_SEQ absent ($(grep -c 'VLLM_V41_MULTI_SEQ' "$BACKUP/rec.env.$TS") lines), max-num-seqs: 1 ($(grep -cE '^max-num-seqs: 1$' "$BACKUP/serve-pp2.yaml.$TS") line)"
  say "current: $(grep -E '^export VLLM_USE_V2_MODEL_RUNNER=' "$RUN/rec.env" | tail -1), MULTI_SEQ lines=$(grep -c 'VLLM_V41_MULTI_SEQ' "$RUN/rec.env"), $(grep -E '^max-num-seqs' "$RUN/serve-pp2.yaml")"
  say "nothing written; rerun without --check to perform the rollback"
  exit 0
fi

# 1. Both files, or neither.
cp "$BACKUP/rec.env.$TS" "$RUN/rec.env.tmp" || die "rec.env copy failed"
cp "$BACKUP/serve-pp2.yaml.$TS" "$RUN/serve-pp2.yaml.tmp" || die "yaml copy failed"
mv "$RUN/rec.env.tmp" "$RUN/rec.env" || die "rec.env install failed"
mv "$RUN/serve-pp2.yaml.tmp" "$RUN/serve-pp2.yaml" || die "yaml install failed"

# 2. Verify the restored state before touching the server.
mrv2=$(grep -c '^export VLLM_USE_V2_MODEL_RUNNER=1' "$RUN/rec.env")
msq=$(grep -c 'VLLM_V41_MULTI_SEQ' "$RUN/rec.env")
seqs=$(grep -cE '^max-num-seqs: 1$' "$RUN/serve-pp2.yaml")
say "restored: MRV2=1 lines=$mrv2  MULTI_SEQ lines=$msq  max-num-seqs: 1 lines=$seqs"
if [ "$mrv2" != 1 ] || [ "$msq" != 0 ] || [ "$seqs" != 1 ]; then
  die "restored files do not match the MRV2 profile; not restarting the server"
fi

# 3. Restart. The old process group goes first, or the port stays bound.
old=$(cat "$RUN/state/serve-pp2.pid" 2>/dev/null)
if [ -n "$old" ]; then kill -9 -- "-$old" 2>/dev/null; fi
pgrep -af '[v]llm.entrypoints|[E]ngineCore' | cut -d' ' -f1 | xargs -r kill -9 2>/dev/null
sleep 8
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
  | tr -d ' ' | grep -v '^$' | xargs -r kill -9 2>/dev/null
sleep 6

setsid bash "$RUN/run_serve.sh" serve-pp2 > /tmp/rollback-restart.log 2>&1 < /dev/null &
say "restarting serve-pp2; polling /health"

for i in $(seq 1 45); do
  code=$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' 127.0.0.1:18042/health 2>/dev/null) || code=000
  if [ "$code" = 200 ]; then
    say "health=200 after ~$((i * 10))s; MRV2 production profile is back"
    exit 0
  fi
  sleep 10
done

say "health never reached 200; see $RUN/state/serve-pp2.log and /tmp/rollback-restart.log"
exit 1
