"""Register the vision projector in the offline model manifest.

The fetch script enumerates the four text shards as ``idx:size:sha256`` and
derives names from that pattern, so mmproj cannot join SHARDS. It gets its own
list plus a loop that reuses verify(). The download was pinned to ``main``
because the pinned REV predates the projector's upload, so the digest written
here is what makes the copy reproducible.
"""

import sys

FETCH = "/opt/dsv100-bundle/scripts/fetch-gguf-aria2.sh"
SUMS = "/opt/dsv100-models/SHA256SUMS.weights"

MMPROJ = "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf"
SIZE = 972208096
SHA = "0fdc4b7693f287e9665940cf42bd39c546ffe4f0def89c569d7d0e45d60d2df1"

# 1. Fetch script: add a non-shard list and its loop.
src = open(FETCH).read()

ANCHOR = ')\n\nuris_for() {'
assert src.count(ANCHOR) == 1, f"anchors for EXTRAS: {src.count(ANCHOR)}"

EXTRAS_BLOCK = f''')
# Files that do not follow the shard naming. mmproj postdates REV (it lives on
# main), so it is pinned by digest alone and fetched from the moving branch.
# name:size:sha256
EXTRAS=(
"{MMPROJ}:{SIZE}:{SHA}"
)
uris_for() {{'''

src = src.replace(ANCHOR, EXTRAS_BLOCK)

LOOP_ANCHOR = 'log "DONE"'
assert src.count(LOOP_ANCHOR) == 1

EXTRAS_LOOP = '''for entry in "${EXTRAS[@]}"; do
  IFS=: read -r f size sha <<<"$entry"
  dst="$OUT/$f"
  if [ -f "$dst" ] && verify "$f" "$size" "$sha"; then
    continue
  fi
  if [ -f "$dst" ]; then
    log "DISCARD $f (existing copy failed verification)"
    rm -f "$dst" "$dst.aria2" "$OUT/.verified-$f"
  fi
  log "START $f size=$size"
  rc=1
  for attempt in 1 2 3 4 5 6 7 8; do
    curl -L --retry 20 --retry-delay 5 --retry-all-errors \\
      --continue-at - --output "$dst.part" \\
      "https://hf-mirror.com/$REPO/resolve/main/$f"
    rc=$?
    log "curl attempt=$attempt rc=$rc $f"
    [ "$rc" -eq 0 ] && break
    sleep $((attempt * 15))
  done
  if [ "$rc" -ne 0 ]; then
    log "FAILED $f after retries"
    continue
  fi
  mv -f "$dst.part" "$dst"
  verify "$f" "$size" "$sha" || { rm -f "$dst"; log "REMOVED $f (digest mismatch)"; continue; }
done
log "DONE"'''

src = src.replace(LOOP_ANCHOR, EXTRAS_LOOP)
open(FETCH, "w").write(src)

# 2. Checksum manifest.
sums = open(SUMS).read()
line = f"{SHA}  ./gguf/{MMPROJ}\n"
if MMPROJ not in sums:
    if not sums.endswith("\n"):
        sums += "\n"
    open(SUMS, "w").write(sums + line)
print("registered", MMPROJ)
