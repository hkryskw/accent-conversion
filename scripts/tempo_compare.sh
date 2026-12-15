#!/bin/bash
# Compare tempo strategies on the massugu test.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/test_inbox/out
W=$OUT/_work

# word timings of the learner recording
$PY - <<'EOF'
import json, sys
sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
d = json.load(open("/mnt/d/自研模型/accent-conversion/test_inbox/out/_work/massugu-test_asr2.json", encoding="utf-8"))
json.dump(d, open("/mnt/d/自研模型/accent-conversion/test_inbox/out/_work/massugu_words.json", "w", encoding="utf-8"), ensure_ascii=False)
print("words file ready", list(d))
EOF

echo "=== keep: speech-only tempo, cap 1.25 ==="
$PY "$AC/scripts/speech_tempo.py" --wav "$OUT/massugu-test_keep.wav" \
  --words "$W/massugu_words.json" --target 2.96 --out "$W/keep_speech.wav"

echo "=== repair: speech-only tempo, cap 1.25 ==="
$PY "$AC/scripts/speech_tempo.py" --wav "$OUT/massugu-test_repair.wav" \
  --words "$W/massugu_words.json" --target 2.96 --out "$W/repair_speech.wav"

cp -f "$W/keep_speech.wav" "$OUT/massugu-test_keep_stempo.wav"
cp -f "$W/repair_speech.wav" "$OUT/massugu-test_repair_stempo.wav"
for f in "$OUT"/massugu-test_*stempo.wav; do
  printf '%-42s %s s\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
