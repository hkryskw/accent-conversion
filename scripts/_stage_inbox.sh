#!/usr/bin/env bash
# Stage the single target file into test_inbox with its transcript.
set -eu
AC="/mnt/d/自研模型/accent-conversion"
SRC="/mnt/d/自研模型/test-audio/前に進んでください.wav"
DST="$AC/test_inbox/前に進んでください.wav"
TXT="$AC/test_inbox/前に進んでください.txt"

cp -f "$SRC" "$DST"
printf 'まえにすすんでください' > "$TXT"

echo "=== staged ==="
ls -la "$DST" "$TXT"
echo "=== txt bytes (hexdump head) ==="
head -c 64 "$TXT" | xxd | head -4
echo "=== txt content ==="
cat "$TXT"; echo
