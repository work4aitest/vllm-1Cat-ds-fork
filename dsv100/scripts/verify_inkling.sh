#!/usr/bin/env bash
# Verify Inkling-2-Small UD-IQ3_XXS GGUF shards: exact sizes + sha256 of shards 00002-00006.
set -uo pipefail
ROOT=/home/gpu19/models/Inkling-2-Small-GGUF
DEST=$ROOT/UD-IQ3_XXS

declare -A EXP=(
  [Inkling-2-Small-UD-IQ3_XXS-00001-of-00006.gguf]=11953184
  [Inkling-2-Small-UD-IQ3_XXS-00002-of-00006.gguf]=47925898240
  [Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf]=49046979872
  [Inkling-2-Small-UD-IQ3_XXS-00004-of-00006.gguf]=49046979872
  [Inkling-2-Small-UD-IQ3_XXS-00005-of-00006.gguf]=47617928608
  [Inkling-2-Small-UD-IQ3_XXS-00006-of-00006.gguf]=32336267584
  [mmproj-F16.gguf]=658223328
)

echo "===== SIZE CHECK ====="
allok=1
for n in $(printf '%s\n' "${!EXP[@]}" | sort); do
  f="$DEST/$n"; [ "$n" = "mmproj-F16.gguf" ] && f="$ROOT/$n"
  got=$(stat -c%s "$f" 2>/dev/null || echo MISSING)
  if [ "$got" = "${EXP[$n]}" ]; then
    printf 'SIZE_OK   %-52s %s\n' "$n" "$got"
  else
    printf 'SIZE_BAD  %-52s got=%s expected=%s\n' "$n" "$got" "${EXP[$n]}"; allok=0
  fi
done

echo
echo "===== SHA256 (shards 00002-00006) ====="
cat > /tmp/inkling_shards.sha256 <<'EOF'
db45eaba997e37122125683b3abaf792a85ceaf93ad5510b937323735a8f2ef1  Inkling-2-Small-UD-IQ3_XXS-00002-of-00006.gguf
f401aada8b3f564fa9098ee024c6989a61ea4fd3c6d79e8b2a1ef76accd1a7e2  Inkling-2-Small-UD-IQ3_XXS-00003-of-00006.gguf
6397562b487020fffce73faf0dd9759a5898c10da1397494fa8b426366932075  Inkling-2-Small-UD-IQ3_XXS-00004-of-00006.gguf
196b683a6fdc331cd2859f2ab7e7f5e583ec38890c7f6d031514f8b202e9dd18  Inkling-2-Small-UD-IQ3_XXS-00005-of-00006.gguf
16a486a8ff5064df8fee0c28426c267eca403733141ffdb1994b98323a009006  Inkling-2-Small-UD-IQ3_XXS-00006-of-00006.gguf
EOF
sha_rc=0
# Hash the five large shards concurrently (64 cores, disk-bound); each job writes
# its own line so a failure is attributable, then the manifest verdict is replayed.
: > /tmp/inkling_sha_results.txt
while read -r want name; do
  (
    got=$(nice -n 19 ionice -c3 sha256sum "$DEST/$name" | cut -d" " -f1)
    if [ "$got" = "$want" ]; then echo "OK   $name"; else echo "FAILED $name got=$got want=$want"; fi
  ) >> /tmp/inkling_sha_results.txt &
done < /tmp/inkling_shards.sha256
wait
sort -k2 /tmp/inkling_sha_results.txt
if grep -q "FAILED" /tmp/inkling_sha_results.txt; then sha_rc=1; fi
echo "--- sha256sum -c equivalent verdict ---"
( cd "$DEST" && nice -n 19 ionice -c3 sha256sum -c /tmp/inkling_shards.sha256 ) || sha_rc=$?

echo
echo "===== TOTALS ====="
qsum=$(stat -c%s "$DEST"/*-of-00006.gguf | paste -sd+ | bc)
echo "quant_dir_bytes=$qsum   (contract stated 225986223385, delta=$((qsum-225986223385)))"
rsum=$(stat -c%s "$DEST"/*-of-00006.gguf "$ROOT/mmproj-F16.gguf" | paste -sd+ | bc)
echo "all_files_bytes=$rsum"
echo "du_bytes=$(du -sb "$ROOT" | cut -f1)"
echo
df -h /
echo
echo "sizes_ok=$allok sha256_rc=$sha_rc"
