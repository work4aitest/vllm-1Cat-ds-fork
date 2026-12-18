#!/usr/bin/env bash
# Robust single-file fetch: split into byte-range chunks downloaded in parallel
# to separate part files, each verified to its exact expected length, then
# concatenated and finally verified end to end. Avoids the curl -C -/--retry
# duplication bug that overshot shard 00003 by 344 pages.
set -uo pipefail
ROOT=/home/gpu19/models/Inkling-2-Small-GGUF
DEST=$ROOT/UD-IQ3_XXS
PART=$ROOT/parts
BASE=https://modelscope.cn/models/unsloth/Inkling-2-Small-GGUF/resolve/master
NAME=Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf
URL=$BASE/UD-IQ3_XXS/$NAME
TOTAL=49046979872
CHUNK=$((6*1024*1024*1024))   # 6 GiB per chunk
CONC=4                        # concurrent chunk fetchers

mkdir -p "$PART"
LOG=$ROOT/logs/chunked-00003.log
: > "$LOG"

# Build chunk table: idx|start|end|len
python3 - "$TOTAL" "$CHUNK" <<'PY' > "$PART/chunks.txt"
import sys
total=int(sys.argv[1]); chunk=int(sys.argv[2])
i=0; start=0
while start < total:
    end=min(start+chunk, total)-1
    print(f"{i}|{start}|{end}|{end-start+1}")
    start=end+1; i+=1
PY
echo "chunks: $(wc -l < "$PART/chunks.txt")" >>"$LOG"

fetch_chunk() {
  local idx="$1" start="$2" end="$3" len="$4"
  local pf="$PART/$NAME.part$idx"
  local attempt=0
  while :; do
    local cur=0
    [ -f "$pf" ] && cur=$(stat -c%s "$pf" 2>/dev/null || echo 0)
    if [ "$cur" -eq "$len" ]; then echo "part$idx COMPLETE $cur" >>"$LOG"; return 0; fi
    if [ "$cur" -gt "$len" ]; then echo "part$idx OVERSIZE $cur > $len, restarting" >>"$LOG"; rm -f "$pf"; cur=0; fi
    attempt=$((attempt+1))
    [ "$attempt" -gt 300 ] && { echo "part$idx GIVEUP at $cur" >>"$LOG"; return 1; }
    # Explicit absolute range, no -C - and no --retry: a short read is retried
    # from the exact on-disk offset by the loop itself.
    local from=$((start+cur))
    echo "part$idx attempt $attempt range $from-$end" >>"$LOG"
    curl -sS -L --connect-timeout 30 --speed-limit 1024 --speed-time 90 \
         -r "${from}-${end}" "$URL" >>"$pf" 2>>"$LOG"
    sleep 2
  done
}

running=0
while IFS='|' read -r idx start end len; do
  fetch_chunk "$idx" "$start" "$end" "$len" &
  running=$((running+1))
  if [ "$running" -ge "$CONC" ]; then wait -n; running=$((running-1)); fi
done < "$PART/chunks.txt"
wait

# Verify every part length before assembly.
fail=0
while IFS='|' read -r idx start end len; do
  pf="$PART/$NAME.part$idx"
  got=$(stat -c%s "$pf" 2>/dev/null || echo 0)
  if [ "$got" != "$len" ]; then echo "PART_BAD part$idx got=$got want=$len" >>"$LOG"; fail=1; fi
done < "$PART/chunks.txt"
if [ "$fail" != 0 ]; then echo "ASSEMBLY_ABORTED" >>"$LOG"; exit 1; fi

echo "assembling..." >>"$LOG"
: > "$DEST/$NAME"
while IFS='|' read -r idx start end len; do
  cat "$PART/$NAME.part$idx" >> "$DEST/$NAME"
done < "$PART/chunks.txt"

got=$(stat -c%s "$DEST/$NAME")
echo "assembled $got expected $TOTAL" >>"$LOG"
if [ "$got" != "$TOTAL" ]; then echo "ASSEMBLED_SIZE_BAD" >>"$LOG"; exit 1; fi

echo "hashing..." >>"$LOG"
sum=$(nice -n 19 ionice -c3 sha256sum "$DEST/$NAME" | cut -d' ' -f1)
want=f401aada8b3f564fa9098ee024c6989a61ea4fd3c6d79e8b2a1ef76accd1a7e2
if [ "$sum" = "$want" ]; then
  echo "SHA256_OK $NAME $sum" >>"$LOG"
  echo "CHUNKED_00003_COMPLETE" >>"$LOG"
  rm -f "$PART/$NAME".part*
else
  echo "SHA256_FAILED got=$sum want=$want" >>"$LOG"
  exit 1
fi
