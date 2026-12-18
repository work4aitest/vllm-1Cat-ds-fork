#!/bin/bash
# fetch-gguf-aria2.sh — download the four pinned GGUF shards with aria2c.
#
# aria2c replaces the hand-rolled dlseg.sh. It already handles ranged resume,
# segmented connections, retry with backoff, and control-file persistence; the
# custom script had three separate defects in exactly those areas.
#
# Each shard is fetched in file order, not in parallel: measured aggregate
# throughput is roughly fixed per client IP (~1.3-2.0 MiB/s) whether it is
# spread over 16 connections on one file or over 48 connections on three, so
# parallel shards only add a way to lose more work at once.
#
# Multiple mirrors are offered for the same object. aria2c treats additional
# URIs as alternates for one download, so a stalled or rate-limited mirror is
# replaced without restarting the transfer.
set -uo pipefail

REV=ad1e899190574bee6c66d0112afc00a945737869
REPO=ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
BASE="DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS"
OUT=/opt/dsv100-models/gguf
LOG=/opt/dsv100-bundle/logs/fetch-aria2.log
LOCK=/opt/dsv100-models/gguf/.aria2.lock

mkdir -p "$OUT"
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

exec 9>"$LOCK"
if ! flock -n 9; then log "ANOTHER FETCHER HOLDS THE LOCK"; exit 1; fi

# name:size:sha256
SHARDS=(
"00002:39388449504:cec1b2c3da429dc768b8bb9bc4dc4403d81f74d34db660a6a34ee3e555bf2c70"
"00003:39246891616:9d9c2140fcb134a0b9a74dedd0e5167e68077af6d08ce7f856bce112f0a35dd3"
"00001:39075714624:d46efb67ccffd8fb5d7f18b423896381b9e06d8491e161c370ddf3b05b07e050"
"00004:20527837312:9b790a2297ed3cdede379fc984f4a52bb95f3b23724c797af11d1fa6a69db059"
)

uris_for() {
  local f=$1
  printf '%s\n' \
    "https://hf-mirror.com/$REPO/resolve/$REV/$f" \
    "https://huggingface.co/$REPO/resolve/$REV/$f" \
    "https://aifasthub.com/$REPO/resolve/$REV/$f"
}

verify() {
  local f=$1 want_size=$2 want_sha=$3
  local got_size got_sha
  # Hashing a 39 GB shard costs minutes. Record the pass so a restart does not
  # redo it; the marker is keyed to the digest so a changed target re-verifies.
  local mark="$OUT/.verified-$f"
  if [ -f "$mark" ] && [ "$(cat "$mark")" = "$want_sha" ]; then
    return 0
  fi
  got_size=$(stat -c%s "$OUT/$f" 2>/dev/null || echo 0)
  if [ "$got_size" != "$want_size" ]; then
    log "SIZE-MISMATCH $f got=$got_size want=$want_size"
    return 1
  fi
  got_sha=$(sha256sum "$OUT/$f" | cut -d' ' -f1)
  if [ "$got_sha" != "$want_sha" ]; then
    log "SHA-MISMATCH $f got=$got_sha want=$want_sha"
    return 1
  fi
  printf '%s\n' "$want_sha" > "$mark"
  log "VERIFIED $f"
  return 0
}

for entry in "${SHARDS[@]}"; do
  IFS=: read -r idx size sha <<<"$entry"
  f="$BASE-$idx-of-00004.gguf"
  dst="$OUT/$f"

  if [ -f "$dst" ] && verify "$f" "$size" "$sha"; then
    continue
  fi

  # A file that is the right size but the wrong digest is corrupt; aria2c would
  # happily resume into it, so clear it and its control file first.
  if [ -f "$dst" ]; then
    log "DISCARD $f (existing copy failed verification)"
    rm -f "$dst" "$dst.aria2" "$OUT/.verified-$f"
  fi

  log "START $f size=$size"
  mapfile -t uris < <(uris_for "$f")

  rc=1
  for attempt in 1 2 3 4 5 6 7 8; do
    aria2c \
      -x16 -s16 -k1M \
      --file-allocation=none \
      --continue=true \
      --max-tries=5 --retry-wait=10 \
      --timeout=30 --connect-timeout=20 \
      --lowest-speed-limit=10K \
      --auto-save-interval=20 \
      --disk-cache=64M \
      --console-log-level=warn \
      --summary-interval=60 \
      --log-level=warn \
      -l "$LOG" \
      -d "$OUT" -o "$f" \
      "${uris[@]}" >/dev/null 2>&1
    rc=$?
    log "aria2 attempt=$attempt rc=$rc $f"

    if [ "$rc" -eq 0 ]; then break; fi
    # 3 = resource not found, 9 = not enough disk; retrying cannot help
    [ "$rc" -eq 3 ] && { log "GIVEUP $f (rc=$rc, object missing)"; break; }
    [ "$rc" -eq 9 ] && { log "GIVEUP $f (rc=$rc, disk full)"; break; }
    sleep $((attempt * 15))
  done

  if [ "$rc" -ne 0 ]; then
    log "FAILED $f after retries"
    continue
  fi
  verify "$f" "$size" "$sha" || { rm -f "$dst" "$dst.aria2"; log "REMOVED $f (digest mismatch)"; continue; }
  verify "$f" "$size" "$sha" || { rm -f "$dst" "$dst.aria2" "$OUT/.verified-$f"; log "REMOVED $f (digest mismatch)"; continue; }
done

log "DONE"
