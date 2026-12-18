#!/bin/bash
# after-download.sh — wait for the four GGUF shards, then validate and bring the
# server up unattended.
#
# Nothing here is new logic: it sequences the pieces that were each verified
# separately (aria2c completion, preflight-weights, verify-tensor-coverage,
# start-pp2, warmup, smoke, bench, determinism, longctx) so the deployment does
# not need a human present when the last shard lands.
#
# Usage: after-download.sh [--wait-only]
#   --wait-only   stop after the shards verify; do not start the server
#
# State: /opt/dsv100-bundle/state/after-download.done (idempotent; delete to rerun)
set -uo pipefail

BUNDLE=${BUNDLE:-/opt/dsv100-bundle}
ENGINE=${ENGINE:-/opt/dsv100-engine}
MODELS=${MODELS:-/opt/dsv100-models}
DIR=$MODELS/gguf
BASE=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS
LOG=$BUNDLE/logs/after-download.log
STATE=$BUNDLE/state/after-download.done
PY=$ENGINE/.venv-pp2/bin/python
PORT=${PORT:-18042}
WAIT_ONLY=0
[ "${1:-}" = "--wait-only" ] && WAIT_ONLY=1

mkdir -p "$BUNDLE/state" "$BUNDLE/logs"
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }
die() { log "FATAL $*"; exit 1; }

# One runner at a time. A second copy would race the first through start-pp2.
exec 8>"$BUNDLE/state/after-download.lock"
flock -n 8 || { log "another after-download.sh holds the lock; exiting"; exit 1; }

if [ -f "$STATE" ]; then
    log "already completed at $(cat "$STATE"); remove $STATE to rerun"
    exit 0
fi

# --- pinned sizes and digests ---------------------------------------------
declare -A SIZE SHA
SIZE[00001]=39075714624; SHA[00001]=d46efb67ccffd8fb5d7f18b423896381b9e06d8491e161c370ddf3b05b07e050
SIZE[00002]=39388449504; SHA[00002]=cec1b2c3da429dc768b8bb9bc4dc4403d81f74d34db660a6a34ee3e555bf2c70
SIZE[00003]=39246891616; SHA[00003]=9d9c2140fcb134a0b9a74dedd0e5167e68077af6d08ce7f856bce112f0a35dd3
SIZE[00004]=20527837312; SHA[00004]=9b790a2297ed3cdede379fc984f4a52bb95f3b23724c797af11d1fa6a69db059

# Cheap: a shard is "complete" by size alone. Digest verification reads 138 GiB,
# so it runs once after every size matches, never on each poll.
shard_sized() {
    local i=$1 f="$DIR/$BASE-$1-of-00004.gguf"
    [ -f "$f" ] || return 1
    [ -L "$f" ] && return 1
    # aria2c preallocates, so st_size reports the *final* length while the file is
    # still sparse: shard 00003 read 37 GB of 39 GB when only 6.6 GB existed.
    # Requiring st_blocks >= size means every byte is actually on disk. `-k1M`
    # and 1 MiB-aligned splits keep the file non-sparse, so this holds exactly.
    [ "$(stat -c %s -- "$f")" = "${SIZE[$i]}" ] || return 1
    [ $(( $(stat -c %b -- "$f") * 512 )) -ge "${SIZE[$i]}" ] || return 1
    # aria2c deletes its control file only when the download is complete.
    [ -e "$f.aria2" ] && return 1
    return 0
}

# --- phase 1: wait ---------------------------------------------------------
# Poll on file size, not on the fetcher's log: the log is written by aria2c and
# by the wrapper, and a "DONE" line only appears once every shard has passed its
# own verification. Checking the artefacts directly is the same evidence.
log "waiting for 4 shards in $DIR"
last_pct=-1
while :; do
    done_n=0; bytes=0
    for i in 00001 00002 00003 00004; do
        f="$DIR/$BASE-$i-of-00004.gguf"
        if [ -f "$f" ] && [ ! -L "$f" ]; then
            if shard_sized "$i"; then
                s=${SIZE[$i]}
            else
                # Allocated blocks, not st_size: the latter is already the final
                # length on a preallocated-but-sparse shard.
                s=$(stat -c %b -- "$f" 2>/dev/null || echo 0); s=$(( s * 512 ))
                [ "$s" -gt "${SIZE[$i]}" ] && s=${SIZE[$i]}
            fi
            bytes=$((bytes + s))
        fi
        shard_sized "$i" && done_n=$((done_n + 1))
    done
    total=138238893056
    pct=$(( bytes * 100 / total ))
    if [ "$pct" -ne "$last_pct" ]; then
        log "progress $done_n/4 complete, $pct% ($(( bytes / 1073741824 )) GiB of 128.74 GiB)"
        last_pct=$pct
    fi
    [ "$done_n" -eq 4 ] && break

    # A fetcher that died must not be waited on forever.
    if ! pgrep -x aria2c >/dev/null 2>&1 \
       && ! pgrep -f 'fetch-gguf-aria2[.]sh' >/dev/null 2>&1 \
       && ! pgrep -x sha256sum >/dev/null 2>&1; then
        log "WARN no aria2c, no sha256sum, no fetcher wrapper — nothing is downloading"
        log "WARN shards verified so far: $done_n/4"
        die "downloader is gone; restart fetch-gguf-aria2.sh and rerun this script"
    fi
    sleep 300
done
log "all four shards present at their pinned sizes; verifying digests (reads 138 GiB)"
for i in 00001 00002 00003 00004; do
    f="$DIR/$BASE-$i-of-00004.gguf"
    # fetch-gguf-aria2.sh leaves a .verified- marker only after its own sha256
    # check passed; trust it rather than re-reading the same 39 GB.
    # Trust the fetcher's .verified- marker rather than re-reading 39 GB, but only
    # when its *content* is the digest we want: a stale marker must not count.
    mark="$DIR/.verified-$(basename "$f")"
    if [ -f "$mark" ] && [ "$(cat "$mark")" = "${SHA[$i]}" ]; then
        log "sha256 OK  $i (verified by the fetcher)"
        continue
    fi
    if printf '%s  %s\n' "${SHA[$i]}" "$f" | sha256sum -c --status -; then
        log "sha256 OK  $i"
        printf '%s\n' "${SHA[$i]}" > "$mark"
    else
        # A wrong digest here means a corrupt download, not a transient error.
        die "sha256 MISMATCH on shard $i — remove it and rerun the fetcher"
    fi
done
log "all four shards digest-verified"

# --- phase 2: layout and tensor contract ----------------------------------
if [ -f "$BUNDLE/scripts/preflight-weights.sh" ]; then
    if ! out=$(bash "$BUNDLE/scripts/preflight-weights.sh" "$DIR" 2>&1); then
        printf '%s\n' "$out" | sed 's/^/  /' | tee -a "$LOG"
        die "weight layout check failed"
    fi
    log "weight layout: $(printf '%s\n' "$out" | tail -1)"
fi
if [ -f "$BUNDLE/scripts/verify-tensor-coverage.py" ]; then
    if ! out=$("$PY" "$BUNDLE/scripts/verify-tensor-coverage.py" "$DIR" 2>&1); then
        printf '%s\n' "$out" | grep -vE 'FutureWarning|warnings\.warn' | sed 's/^/  /' | tee -a "$LOG"
        die "tensor contract check failed"
    fi
    log "tensor contract: $(printf '%s\n' "$out" | tail -1 | sed 's/^ *//')"
fi

if [ "$WAIT_ONLY" -eq 1 ]; then
    log "WAIT-ONLY requested; stopping before serve"
    exit 0
fi

# --- phase 3: serve -------------------------------------------------------
log "starting serve-pp2"
if ! bash "$ENGINE/run-pp2/start-pp2.sh" serve-pp2 >>"$LOG" 2>&1; then
    die "start-pp2.sh failed; see $ENGINE/run-pp2/state/serve-pp2.log"
fi

# Readiness: /health answers only after every worker has loaded and joined.
deadline=$(( $(date +%s) + 900 ))
until curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if [ "$(date +%s)" -gt "$deadline" ]; then
        tail -40 "$ENGINE/run-pp2/state/serve-pp2.log" | sed 's/^/  /' | tee -a "$LOG"
        die "health did not come up within 15 min"
    fi
    sleep 10
done
log "health OK on port $PORT"

# --- phase 4: validation --------------------------------------------------
cd "$BUNDLE/scripts" || die "no $BUNDLE/scripts"
run_step() {   # run_step <label> <cmd...>
    local label=$1; shift
    log "--- $label"
    if "$@" >>"$LOG" 2>&1; then log "$label: PASS"; else log "$label: FAIL"; FAILED=1; fi
}
FAILED=0
if [ -f "$ENGINE/repo/harness/warmup.py" ]; then
    run_step "warmup" "$PY" "$ENGINE/repo/harness/warmup.py" "http://127.0.0.1:$PORT"
fi
# smoke.sh takes <log> <port>, the other three take <port>: pass both explicitly
# so a non-default PORT is not silently checked against 18042.
run_step "smoke"       bash "$BUNDLE/scripts/smoke.sh" "$ENGINE/run-pp2/state/serve-pp2.log" "$PORT"
run_step "bench"       bash "$BUNDLE/scripts/bench.sh" "$PORT" baseline
run_step "determinism" bash "$BUNDLE/scripts/determinism.sh" "$PORT" 3
run_step "longctx"     bash "$BUNDLE/scripts/longctx.sh" "$PORT"

if [ "$FAILED" -eq 0 ]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE"
    log "DONE all validation steps passed"
else
    log "DONE WITH FAILURES — see the FAIL lines above; server is left running"
fi
exit "$FAILED"
