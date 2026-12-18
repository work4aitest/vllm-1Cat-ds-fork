#!/usr/bin/env bash
# Remote progress poller for the Inkling-2-Small parallel download.
# Prints one status line per 60s and exits when the manager reports completion.
ROOT=/home/gpu19/models/Inkling-2-Small-GGUF
DEST=$ROOT/UD-IQ3_XXS
declare -A EXP=(
  [Inkling-2-Small-UD-IQ3_XXS-00001-of-00006.gguf]=11953184
  [Inkling-2-Small-UD-IQ3_XXS-00002-of-00006.gguf]=47925898240
  [Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf]=49046979872
  [Inkling-2-Small-UD-IQ3_XXS-00004-of-00006.gguf]=49046979872
  [Inkling-2-Small-UD-IQ3_XXS-00005-of-00006.gguf]=47617928608
  [Inkling-2-Small-UD-IQ3_XXS-00006-of-00006.gguf]=32336267584
  [mmproj-F16.gguf]=658223328
)
TOTAL_EXP=226644446713
prev=0; prevt=$(date +%s)
while :; do
  now=$(date +%s)
  tot=0; line=""
  for n in "${!EXP[@]}"; do
    f="$DEST/$n"; [ "$n" = "mmproj-F16.gguf" ] && f="$ROOT/$n"
    s=$(stat -c%s "$f" 2>/dev/null || echo 0)
    tot=$((tot+s))
    short=${n#Inkling-2-Small-UD-IQ3_XXS-}; short=${short%-of-00006.gguf}
    line="$line $short=$((s/1048576))M/$(( EXP[$n]/1048576 ))M"
  done
  dt=$((now-prevt)); [ "$dt" -le 0 ] && dt=1
  rate=$(( (tot-prev)/dt/1024 ))
  pct=$(awk -v t=$tot -v e=$TOTAL_EXP 'BEGIN{printf "%.2f", t*100/e}')
  echo "[$(date +%H:%M:%S)] total=$((tot/1073741824))GiB pct=${pct}% rate=${rate}KiB/s |$line"
  prev=$tot; prevt=$now

  if grep -q "ALL COMPLETE" "$ROOT/logs/manager.log" 2>/dev/null; then
    echo "=== MANAGER REPORTS COMPLETE ==="; tail -20 "$ROOT/logs/manager.log"; exit 0
  fi
  if grep -q "INCOMPLETE\|GIVEUP" "$ROOT/logs/manager.log" 2>/dev/null; then
    echo "=== MANAGER REPORTS FAILURE ==="; tail -30 "$ROOT/logs/manager.log"; exit 1
  fi
  if ! pgrep -f "[d]l_inkling_par.sh" >/dev/null; then
    echo "=== RUNNER PROCESS GONE (unexpected) ==="; tail -30 "$ROOT/logs/manager.log" 2>/dev/null; exit 2
  fi
  sleep 60
done
