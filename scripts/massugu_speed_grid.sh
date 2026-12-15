#!/bin/bash
# Render the speed grid correctly: content = tempo-adjusted, reference = learner raw.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/test_inbox/out
W=$OUT/_work
RAW=$OUT/massugu-test_raw.wav

rm -rf "$AC/baseline_outputs/bridge_v1"   # stray dir from a mistyped run

mkdir -p "$W/grid_ref"
for tag in 115 125 140; do cp -f "$RAW" "$W/grid_ref/g$tag.wav"; done
cat > "$W/grid_texts.json" <<'EOF'
{"g115.wav": "まっすぐ前に進んでください", "g125.wav": "まっすぐ前に進んでください", "g140.wav": "まっすぐ前に進んでください"}
EOF

$PY "$AC/scripts/bridge_batch.py" \
  --wav-dir "$W/grid_ref" --texts "$W/grid_texts.json" \
  --content-dir "$W/grid_src" --stretch-stage none \
  --intelligibility-cfg-rate 0.9 \
  --out "$W/grid_out" 2>&1 | grep -E '\[ok\]|Error|Traceback'

for tag in 115 125 140; do
  cp -f "$W/grid_out/conv_g$tag.wav" "$OUT/massugu-test_speed_$tag.wav" 2>/dev/null
done
for f in "$OUT"/massugu-test_speed_*.wav; do
  [ -f "$f" ] || continue
  printf '%-40s %s s\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
