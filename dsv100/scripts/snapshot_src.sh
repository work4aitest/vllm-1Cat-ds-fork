#!/bin/bash
# Snapshot src-pp2 at its current commit (T07 integrated) for other machines.
# build/ is 3.6G of compiler output that a target machine regenerates; .git is
# kept so the target can inspect the patch series and the snapshot commit.
set -euo pipefail

SRC=/opt/dsv100-engine/src-pp2
OUT=/opt/dsv100-bundle/src
COMMIT=$(git -C "$SRC" rev-parse --short=12 HEAD)
DEST="$OUT/src-pp2-${COMMIT}-t07.tar.gz"

if [ -f "$DEST" ]; then
  echo "already exists: $DEST"
  exit 0
fi

echo "commit: $COMMIT"
cd "$SRC"
tar -czf "$DEST" \
  --exclude='./build' \
  --exclude='./.venv*' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='./vllm/*.so' \
  .

echo "wrote $DEST"
ls -la "$DEST"
sha256sum "$DEST" | tee "${DEST}.sha256"
