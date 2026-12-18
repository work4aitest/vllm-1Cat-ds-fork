#!/usr/bin/env bash
# Parallel per-file downloader for Inkling-2-Small UD-IQ3_XXS from the ModelScope mirror.
# One worker per file; each worker resumes with curl -C - and retries until the
# file reaches its expected size. Partial files from the earlier sequential run
# are reused as-is.
set -uo pipefail
ROOT=/home/gpu19/models/Inkling-2-Small-GGUF
DEST=$ROOT/UD-IQ3_XXS
BASE=https://modelscope.cn/models/unsloth/Inkling-2-Small-GGUF/resolve/master
mkdir -p "$DEST" "$ROOT/logs"

# name|expected_bytes|url_suffix
cat > /tmp/inkling_files.txt <<'EOF'
Inkling-2-Small-UD-IQ3_XXS-00001-of-00006.gguf|11953184|UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00001-of-00006.gguf
Inkling-2-Small-UD-IQ3_XXS-00002-of-00006.gguf|47925898240|UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00002-of-00006.gguf
Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf|49046979872|UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf
Inkling-2-Small-UD-IQ3_XXS-00004-of-00006.gguf|49046979872|UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00004-of-00006.gguf
Inkling-2-Small-UD-IQ3_XXS-00005-of-00006.gguf|47617928608|UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00005-of-00006.gguf
Inkling-2-Small-UD-IQ3_XXS-00006-of-00006.gguf|32336267584|UD-IQ3_XXS/Inkling-2-Small-UD-IQ3_XXS-00006-of-00006.gguf
mmproj-F16.gguf|658223328|mmproj-F16.gguf
EOF

fetch() {
  local name="$1" expected="$2" suffix="$3"
  local out
  if [ "$name" = "mmproj-F16.gguf" ]; then out="$ROOT/$name"; else out="$DEST/$name"; fi
  local log="$ROOT/logs/$name.log"
  local attempt=0
  while :; do
    local cur=0
    [ -f "$out" ] && cur=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$cur" -eq "$expected" ]; then
      echo "COMPLETE $name $cur" >>"$log"; return 0
    fi
    if [ "$cur" -gt "$expected" ]; then
      echo "OVERSIZE $name $cur expected $expected -- truncating" >>"$log"
      truncate -s 0 "$out"
    fi
    attempt=$((attempt+1))
    if [ "$attempt" -gt 200 ]; then
      echo "GIVEUP $name at $cur bytes after $attempt attempts" >>"$log"; return 1
    fi
    echo "attempt $attempt $name from $cur" >>"$log"
    curl -sS -L -C - --connect-timeout 30 --retry 5 --retry-delay 5 \
         --retry-all-errors --speed-limit 1024 --speed-time 60 \
         -o "$out" "$BASE/$suffix" >>"$log" 2>&1
    sleep 3
  done
}

pids=()
while IFS='|' read -r name expected suffix; do
  [ -z "$name" ] && continue
  cur=0; f="$DEST/$name"; [ "$name" = "mmproj-F16.gguf" ] && f="$ROOT/$name"
  [ -f "$f" ] && cur=$(stat -c%s "$f")
  if [ "$cur" -eq "$expected" ]; then
    echo "SKIP $name already complete ($cur)" >>"$ROOT/logs/manager.log"
    continue
  fi
  fetch "$name" "$expected" "$suffix" &
  pids+=($!)
done < /tmp/inkling_files.txt

# mmproj worker must not inherit DEST-based path logic twice; fine as-is.
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "ALL WORKERS DONE fail=$fail" >>"$ROOT/logs/manager.log"

# Final size audit
ok=1
while IFS='|' read -r name expected suffix; do
  [ -z "$name" ] && continue
  f="$DEST/$name"; [ "$name" = "mmproj-F16.gguf" ] && f="$ROOT/$name"
  got=$(stat -c%s "$f" 2>/dev/null || echo MISSING)
  if [ "$got" = "$expected" ]; then
    echo "SIZE_OK $name $got" >>"$ROOT/logs/manager.log"
  else
    echo "SIZE_BAD $name got=$got expected=$expected" >>"$ROOT/logs/manager.log"; ok=0
  fi
done < /tmp/inkling_files.txt

if [ "$ok" = 1 ]; then
  echo "ALL COMPLETE $(du -sb "$ROOT" | cut -f1) bytes total" >>"$ROOT/logs/manager.log"
  dirsum=$(stat -c%s "$DEST"/*-of-00006.gguf "$ROOT/mmproj-F16.gguf" | paste -sd+ | bc)
  echo "SUM_CHECK $dirsum expected $(awk -F"|" "{s+=\$2} END{print s}" /tmp/inkling_files.txt)" >>"$ROOT/logs/manager.log"
else
  echo "INCOMPLETE" >>"$ROOT/logs/manager.log"
fi
