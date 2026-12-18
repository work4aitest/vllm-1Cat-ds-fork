#!/bin/bash
set -e
cd /opt/dsv100-engine/src-pp2
HEAD_SHA=$(git rev-parse --short=12 HEAD)
OUT=/opt/dsv100-bundle/src/src-pp2-${HEAD_SHA}-t07m15.tar.gz

# Source-only: no .git, no build artefacts, no caches.
tar --exclude='./.git' --exclude='./build' --exclude='__pycache__' \
    --exclude='*.pyc' --exclude='./.pytest_cache' \
    --exclude='*.so' --exclude='./dist' --exclude='./*.egg-info' \
    -czf "$OUT" .

echo "HEAD=$HEAD_SHA"
ls -l "$OUT"
tar -tzf "$OUT" | wc -l
sha256sum "$OUT"
