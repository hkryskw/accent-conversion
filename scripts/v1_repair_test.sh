#!/bin/bash
# Does mora repair survive the switch to V1?
set -u
AC=/mnt/d/自研模型/accent-conversion
O=$AC/test_inbox/out
W=$O/_work
REPO=/mnt/d/自研模型/seed-vc
PY=/root/ac-env/bin/python

echo "=== [1] rebuild the repaired (pre-VC) audio with the fixed algorithm ==="
$PY "$AC/scripts/mora_repair.py" \
  --learner "$O/massugu-test_raw.wav" --tts "$W/massugu-test_tts.wav" \
  --words-json "$W/massugu-test_asr2.json" --tts-words-json "$W/massugu-test_tts_asr.json" \
  --text "まっすぐ前に進んでください" --replace まっすぐ \
  --out "$W/repair_prevc.wav" 2>&1 | grep -E 'replacing|pitch_ratio|fit_ms|shortened|gain' || true

echo "=== [2] V1 conversion: keep (raw) ==="
cd "$REPO"
rm -rf "$W/v1_keep"; mkdir -p "$W/v1_keep"
$PY inference.py --source "$O/massugu-test_raw.wav" --target "$O/massugu-test_raw.wav" \
  --output "$W/v1_keep" --diffusion-steps 30 2>&1 | tail -2

echo "=== [3] V1 conversion: repair ==="
rm -rf "$W/v1_repair"; mkdir -p "$W/v1_repair"
$PY inference.py --source "$W/repair_prevc.wav" --target "$O/massugu-test_raw.wav" \
  --output "$W/v1_repair" --diffusion-steps 30 2>&1 | tail -2

cp -f "$W"/v1_keep/*.wav   "$O/massugu_keep_v1.wav"
cp -f "$W"/v1_repair/*.wav "$O/massugu_repair_v1.wav"
for f in "$O"/massugu_keep_v1.wav "$O"/massugu_repair_v1.wav; do
  printf '%-32s %s s\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
