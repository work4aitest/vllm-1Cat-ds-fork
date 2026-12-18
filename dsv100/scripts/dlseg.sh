#!/bin/bash
# dlseg.sh <url> <out> <size> [segments]
# Parallel ranged download into fixed segment files, resumable, then concatenate.
#
# Guards, each from a measured failure:
#   1. flock on <out>.segs/.lock -- a second runner on the same output exits at
#      once. Two runners appending the same range double-write the segment files.
#   2. Per-process .tmp names -- a shared "$f.tmp" lets two curls truncate and
#      interleave into one file, which `cat tmp >> seg` then cements as garbage.
#   3. Validation by HTTP status, NEVER by grepping the payload. A random 16-byte
#      prefix contains 0x3c ('<') about 6% of the time, so a grep for HTML markers
#      rejects real data: that discarded seg017 five times, ~390 MB per round.
#   4. A 200 answer to a non-zero-offset range request is rejected. The server
#      then sends the whole file, and appending it corrupts the segment.
#   5. sync -f every 8 appends: an unclean reboot once erased 21 GB.

URL=$1; OUT=$2; SIZE=$3; SEG=${4:-32}
DIR="$OUT.segs"
LOG=${DL_LOG:-/dev/null}

log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

mkdir -p "$DIR"
exec 8>"$DIR/.lock"
flock -n 8 || { log "another dlseg holds $DIR/.lock; exiting"; exit 0; }

PART=$(( (SIZE + SEG - 1) / SEG ))

i=0
while [ $i -lt "$SEG" ]; do
  S=$((i*PART)); E=$((S+PART-1)); [ $E -ge $SIZE ] && E=$((SIZE-1))
  WANT=$((E-S+1)); F="$DIR/seg$(printf %03d $i)"
  (
    want=$WANT; f=$F; s=$S; e=$E
    tmp="$f.tmp.$$"            # unique per subshell: never share an in-flight file
    fail=0; n=0
    while :; do
      have=$(stat -c%s "$f" 2>/dev/null || echo 0)
      [ "$have" -ge "$want" ] && break
      [ "$have" -gt "$want" ] && { truncate -s "$want" "$f"; break; }
      rm -f "$tmp"
      off=$((s+have))
      # -w reports the status curl actually got. The body is never inspected:
      # status carries the same information and does not misfire on binary data.
      meta=$(curl -sSL --connect-timeout 20 --speed-limit 1 --speed-time 120 \
                  -r "$off-$e" -o "$tmp" -w '%{http_code}' "$URL" 2>/dev/null)
      # 206 is a real range answer. 200 is only acceptable at the very first byte;
      # at any later offset it means the server ignored the range and sent the
      # whole file, which must not be appended.
      if [ "$meta" = 200 ] && [ "$off" -ne 0 ]; then
        rm -f "$tmp"; fail=$((fail+1))
        [ "$fail" -gt 8 ] && { log "GIVEUP seg$i range-ignored"; break; }
        sleep 3; continue
      fi
      case "$meta" in 200|206) : ;; *) rm -f "$tmp"; fail=$((fail+1))
        [ "$fail" -gt 8 ] && { log "GIVEUP seg$i status=$meta"; break; }
        sleep 3; continue ;; esac
      # A speed-time kill leaves a valid prefix, so zero bytes is the only
      # unusable outcome here.
      [ -s "$tmp" ] || { rm -f "$tmp"; fail=$((fail+1))
        [ "$fail" -gt 8 ] && { log "GIVEUP seg$i empty"; break; }
        sleep 3; continue; }
      cat "$tmp" >> "$f"; rm -f "$tmp"; fail=0
      n=$((n+1)); [ $((n % 8)) -eq 0 ] && sync -f "$f"
      have=$(stat -c%s "$f" 2>/dev/null || echo 0)
      [ "$have" -gt "$want" ] && truncate -s "$want" "$f"
      sleep 1
    done
    sync -f "$f" 2>/dev/null
  ) &
  sleep 0.15
  i=$((i+1))
done
wait

T=0; i=0
while [ $i -lt "$SEG" ]; do T=$((T + $(stat -c%s "$DIR/seg$(printf %03d $i)" 2>/dev/null || echo 0))); i=$((i+1)); done
if [ "$T" -eq "$SIZE" ]; then
  # Concatenate segment by segment: a glob would also pick up in-flight .tmp files.
  : > "$OUT"
  i=0
  while [ $i -lt "$SEG" ]; do cat "$DIR/seg$(printf %03d $i)" >> "$OUT"; i=$((i+1)); done
  truncate -s "$SIZE" "$OUT" && rm -f "$DIR"/seg* "$DIR/.lock"
  log "OK   $(basename "$OUT") size=$SIZE"
else
  log "RETRY $(basename "$OUT") have=$T want=$SIZE"
  exit 1
fi
