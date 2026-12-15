#!/bin/bash
# Produce the repaired audio BOTH before VC (splice only) and after VC, so the
# artefact can be attributed to either stage.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/test_inbox/out
W=$OUT/_work

echo "=== [1] repair (pre-VC) ==="
$PY "$AC/scripts/mora_repair.py" \
  --learner "$OUT/massugu-test_raw.wav" \
  --tts "$W/massugu-test_tts.wav" \
  --words-json "$W/massugu-test_asr2.json" \
  --tts-words-json "$W/massugu-test_tts_asr.json" \
  --text "まっすぐ前に進んでください" \
  --replace まっすぐ \
  --out "$W/repair_prevc.wav" 2>&1 | grep -E 'replacing|pitch_ratio|fit_ms|shortened|gain' || true
ffprobe -v error -show_entries format=duration -of csv=p=0 "$W/repair_prevc.wav"

echo "=== [2] VC of the repaired audio ==="
mkdir -p "$W/rp_ref" "$W/rp_content"
cp -f "$OUT/massugu-test_raw.wav" "$W/rp_ref/rp.wav"
cp -f "$W/repair_prevc.wav" "$W/rp_content/rp.wav"
echo '{"rp.wav": "まっすぐ前に進んでください"}' > "$W/rp_texts.json"
$PY "$AC/scripts/bridge_batch.py" --wav-dir "$W/rp_ref" --texts "$W/rp_texts.json" \
  --content-dir "$W/rp_content" --stretch-stage none --intelligibility-cfg-rate 0.9 \
  --out "$W/rp_out" 2>&1 | grep -E '\[ok\]|Error'

cp -f "$W/rp_out/conv_rp.wav" "$OUT/massugu_repair2.wav"
for f in "$W/repair_prevc.wav" "$OUT/massugu_repair2.wav"; do
  printf '%-40s %s s\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
