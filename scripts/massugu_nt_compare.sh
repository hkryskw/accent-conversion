#!/bin/bash
# Compare: keep (no repair, tempo untouched) vs repair (only まっすぐ replaced, gap closed)
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/test_inbox/out
W=$OUT/_work
RAW=$OUT/massugu-test_raw.wav
mkdir -p "$W/nt_ref" "$W/nt_content"
cp -f "$RAW" "$W/nt_ref/keep.wav"; cp -f "$RAW" "$W/nt_ref/repair.wav"
cp -f "$RAW" "$W/nt_content/keep.wav"
cp -f "$W/massugu_repair_raw.wav" "$W/nt_content/repair.wav"
cat > "$W/nt_texts.json" <<'EOF'
{"keep.wav": "まっすぐ前に進んでください", "repair.wav": "まっすぐ前に進んでください"}
EOF

$PY "$AC/scripts/bridge_batch.py" \
  --wav-dir "$W/nt_ref" --texts "$W/nt_texts.json" --content-dir "$W/nt_content" \
  --stretch-stage none --intelligibility-cfg-rate 0.9 \
  --out "$W/nt_out" 2>&1 | grep -E '\[ok\]|Error|Traceback'

cp -f "$W/nt_out/conv_keep.wav"   "$OUT/massugu_keep_nt.wav"
cp -f "$W/nt_out/conv_repair.wav" "$OUT/massugu_repair_nt.wav"
for f in "$OUT"/massugu_*_nt.wav; do
  printf '%-34s %s s\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
