#!/usr/bin/env bash
# preflight-weights.sh: verify the four GGUF shards form the layout the engine's
# GGUF adapter hardcodes, before paying the cost of a model load.
#
# Usage: preflight-weights.sh [dir]
#   dir defaults to the gguf directory the profile points at.
#
# What it proves, per shard, by parsing only the header (so it works on a partial
# download too):
#   * split.count == 4 and the four split.no values are 0,1,2,3 with no repeats
#   * every shard declares split.tensors.count == 1008
#   * the engram hash tensors the adapter maps (deepseek_v41.py:24-27) are present,
#     and per its keep_on_stage() rule they live in the first-stage shard
#
# Why this matters: a wrong layout does not fail at startup, it fails deep inside
# the load with a message about repository ids or a reshape. The ModelScope
# six-shard release is a different layout (1043 tensors) and is NOT compatible.
set -uo pipefail

DIR=${1:-/opt/dsv100-models/gguf}
HDR=$(dirname "$(readlink -f "$0")")/gguf-header.py
[ -f "$HDR" ] || HDR=/opt/dsv100-bundle/scripts/gguf-header.py
PY=${PY:-/opt/dsv100-engine/.venv-pp2/bin/python}
[ -x "$PY" ] || PY=python3

[ -d "$DIR" ] || { echo "preflight-weights: no such directory: $DIR" >&2; exit 1; }

# One shard name is enough to find the family; the suffix is the variable part.
# A path glob, not find -name: bash `*` never matches a leading dot, so the
# `.verified-<family>-00001-of-00004.gguf` digest markers the fetcher leaves
# beside the shards cannot be mistaken for a shard. `find -name` DOES match
# them, and it sorted one of the 65-byte markers first, so `base` became
# `.verified-<family>` and every shard path resolved to that marker: the check
# then reported "FAIL size 65 != 39075714624" for all four, on a complete,
# fully digest-verified set.
shopt -s nullglob
cands=("$DIR"/*-00001-of-00004.gguf)
shopt -u nullglob
first=${cands[0]:-}
if [ -z "$first" ]; then
    echo "preflight-weights: no -00001-of-00004.gguf in $DIR" >&2
    echo "  (a six-shard -of-00006 layout is a different model layout and is not supported)" >&2
    exit 1
fi
if [ "${#cands[@]}" -gt 1 ]; then
    echo "preflight-weights: ${#cands[@]} files match *-00001-of-00004.gguf in $DIR" >&2
    printf '  %s\n' "${cands[@]}" >&2
    echo "  pass the intended directory explicitly" >&2
    exit 1
fi
base=$(basename "$first" | sed 's/-00001-of-00004\.gguf$//')

echo "family: $base"
echo "dir:    $DIR"
echo

fail=0
declare -A seen_no
# Exact byte sizes of the pinned four-shard release. A different size means either
# a partial download or a different revision; both must stop before load.
SIZES='00001:39075714624
00002:39388449504
00003:39246891616
00004:20527837312'
for i in 00001 00002 00003 00004; do
    f="$DIR/$base-$i-of-00004.gguf"
    printf '=== shard %s ===\n' "$i"
    if [ ! -f "$f" ]; then
        echo "  ABSENT ($f)"
        fail=1
        continue
    fi
    # A header is written before the payload, so a shard still downloading parses
    # cleanly while its tensors are not there yet. Loading it fails minutes into
    # start-up with 'cannot reshape array of size ...'. The four pinned sizes are
    # constants of this release, so check them exactly.
    if [ -L "$f" ]; then
        echo "  FAIL is a symlink, not the downloaded shard ($(readlink -- "$f"))"
        fail=1
        continue
    fi
    want_size=$(sed -n "s/^$i://p" <<<"$SIZES")
    got_size=$(stat -c %s -- "$f")
    if [ "$got_size" != "$want_size" ]; then
        pct=$(( got_size * 100 / want_size ))
        echo "  FAIL size $got_size != $want_size (${pct}% downloaded, or truncated)"
        fail=1
        continue
    fi
    out=$("$PY" "$HDR" "$f" 2>&1)
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "  header unreadable (rc=$rc): $(echo "$out" | tail -1)"
        fail=1
        continue
    fi
    names=$("$PY" "$HDR" --names "$f" 2>&1)
    nrc=$?
    if [ "$nrc" -ne 0 ]; then
        echo "  header unreadable (rc=$nrc): $(echo "$names" | tail -1)"
        fail=1
        continue
    fi
    cnt=$(sed -n 's/^split\.count *//p' <<<"$out")
    no=$(sed -n 's/^split\.no *//p' <<<"$out")
    tot=$(sed -n 's/^split\.tensors\.count *//p' <<<"$out")
    blk=$(sed -n 's/^block range *//p' <<<"$out")
    eng=$(sed -n 's/^engram tensors *//p' <<<"$out" | head -1)

    echo "  split.count         ${cnt:-<absent>}"
    echo "  split.no            ${no:-<absent>}"
    echo "  split.tensors.count ${tot:-<absent>}"
    echo "  block range         ${blk:-<none>}"
    echo "  engram tensors      ${eng:-0}"

    [ "${cnt:-}" = 4 ] || { echo "  FAIL split.count is not 4"; fail=1; }
    [ "${tot:-}" = 1008 ] || { echo "  FAIL split.tensors.count is not 1008 (six-shard release is 1043)"; fail=1; }
    case "${no:-}" in
        0|1|2|3)
            if [ -n "${seen_no[$no]:-}" ]; then
                echo "  FAIL split.no $no already used by shard ${seen_no[$no]}"
                fail=1
            else
                seen_no[$no]=$i
            fi
            ;;
        *) echo "  FAIL split.no is not one of 0..3"; fail=1 ;;
    esac
    # The adapter's keep_on_stage() keeps engram_* on the first stage only.
    if [ "$no" = 0 ]; then
        for want in engram_token_map engram_primes engram_offsets engram_multipliers; do
            if ! grep -qxF "$want.weight" <<<"$names"; then
                echo "  FAIL first-stage shard lacks $want.weight"
                fail=1
            fi
        done
        grep -q 'architecture *deepseek41' <<<"$out" || {
            echo "  FAIL first-stage shard does not declare architecture deepseek41"
            fail=1
        }
    else
        # Only top-level engram_* names are governed by keep_on_stage(). Per-layer
        # blk.N.engram_k/q/wkv legitimately ride along with their layer's shard.
        top=$(grep -cE '^engram_[a-z_]+\.weight$' <<<"$names")
        if [ "${top:-0}" -gt 0 ]; then
            echo "  WARN non-first-stage shard carries $top top-level engram_* tensor(s); keep_on_stage() will not serve them from here"
        fi
    fi
    if [ "$no" = 3 ]; then
        for want in token_embd.weight output.weight output_norm.weight; do
            if ! grep -qxF "$want" <<<"$names"; then
                echo "  FAIL last-stage shard lacks $want"
                fail=1
            fi
        done
    fi
    echo
done

echo "=== summary ==="
for n in 0 1 2 3; do
    if [ -n "${seen_no[$n]:-}" ]; then
        echo "  split.no $n -> shard ${seen_no[$n]}"
    else
        echo "  split.no $n -> MISSING"
        fail=1
    fi
done

echo
if [ "$fail" -eq 0 ]; then
    echo "WEIGHT LAYOUT OK"
    exit 0
fi
echo "WEIGHT LAYOUT INCOMPLETE OR INVALID"
exit 1
