#!/bin/bash
# Massugu test: add the "keep performance + tempo normalisation" variant (mode B).
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
IN=$AC/test_inbox
OUT=$IN/out
W=$OUT/_work
mkdir -p "$W/tempo_src" "$W/tempo_out"

cp -f "$OUT/massugu-test_raw.wav" "$W/tempo_src/massugu-test.wav"
cat > "$W/tempo_texts.json" <<'EOF'
{"massugu-test.wav": "まっすぐ前に進んでください"}
EOF

$PY "$AC/scripts/bridge_batch.py" \
  --wav-dir "$W/tempo_src" --texts "$W/tempo_texts.json" \
  --stretch-stage post --stretcher rubberband \
  --intelligibility-cfg-rate 0.9 \
  --out "$W/tempo_out" 2>&1 | grep -E '\[ok\]|Error|Traceback'

cp -f "$W/tempo_out/conv_massugu-test.wav" "$OUT/massugu-test_keep_tempo.wav" 2>/dev/null
d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT/massugu-test_keep_tempo.wav")
echo "keep_tempo duration: $d s"
