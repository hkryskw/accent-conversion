#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

echo "=== prosody_model ==="
ls -la dataset/prosody_model/
echo
echo "=== meta.json raw ==="
wc -c dataset/prosody_model/meta.json
head -c 400 dataset/prosody_model/meta.json; echo
echo
echo "=== core scripts (lines) ==="
for f in scripts/*.py; do
  b=$(basename "$f")
  case "$b" in _*) continue;; esac
  printf '%-40s %5s\n' "$b" "$(wc -l < "$f")"
done | sort -k2 -n -r
