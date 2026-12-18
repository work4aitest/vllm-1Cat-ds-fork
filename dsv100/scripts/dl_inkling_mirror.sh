#!/usr/bin/env bash
# Download Inkling-2-Small UD-IQ3_XXS shards from the ModelScope mirror.
# The HF LFS CDN (cdn-lfs.huggingface.co) is unreachable from this host, so the
# resolver returns no data; ModelScope mirrors the same LFS objects byte-for-byte.
set -uo pipefail
DEST=/home/gpu19/models/Inkling-2-Small-GGUF/UD-IQ3_XXS
BASE=https://modelscope.cn/models/unsloth/Inkling-2-Small-GGUF/resolve/master
mkdir -p "$DEST"
cd "$DEST" || exit 1

shards=(
  "Inkling-2-Small-UD-IQ3_XXS-00001-of-00006.gguf"
  "Inkling-2-Small-UD-IQ3_XXS-00002-of-00006.gguf"
  "Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf"
  "Inkling-2-Small-UD-IQ3_XXS-00004-of-00006.gguf"
  "Inkling-2-Small-UD-IQ3_XXS-00005-of-00006.gguf"
  "Inkling-2-Small-UD-IQ3_XXS-00006-of-00006.gguf"
)

for f in "${shards[@]}"; do
  # -C - resumes a partial file; retry until curl exits cleanly.
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    curl -sS -L -C - --retry 3 --retry-delay 5 --retry-all-errors \
      -o "$f" "$BASE/UD-IQ3_XXS/$f" && break
    echo "retry $attempt for $f" >&2
    sleep 5
  done
  echo "done $f $(stat -c%s "$f" 2>/dev/null) bytes"
done

# The vision projector is optional but cheap (628 MiB) and lives at the repo root.
curl -sS -L -C - --retry 3 --retry-delay 5 --retry-all-errors \
  -o /home/gpu19/models/Inkling-2-Small-GGUF/mmproj-F16.gguf "$BASE/mmproj-F16.gguf"
echo "done mmproj $(stat -c%s /home/gpu19/models/Inkling-2-Small-GGUF/mmproj-F16.gguf 2>/dev/null) bytes"
echo "ALL COMPLETE"
