#!/bin/bash
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D=/mnt/d/自研模型/accent-conversion/baseline_outputs/any_text_demo

echo "=== ASR check on the any-text demo (TTS content) ==="
/root/mlenv/bin/python "$AC/scripts/ac_asr.py" "$D/asr.json" "$D/tts.wav" "$D/converted.wav" 2>&1 | tail -4

echo
echo "=== CER converted vs the input text ==="
$PY - <<'EOF'
import json, unicodedata, jiwer
GT = "明日の会議は九時から始まります。資料を準備しておいてください。"
rows = {r["path"].split("/")[-1]: r["text"] for r in json.load(open("/mnt/d/自研模型/accent-conversion/baseline_outputs/any_text_demo/asr.json", encoding="utf-8"))}
def norm(t):
    t = unicodedata.normalize("NFKC", t or "")
    return "".join(c for c in t if not unicodedata.category(c)[0] in "PS" and not c.isspace())
for k, v in rows.items():
    print(f"  {k:14} CER={jiwer.cer(norm(GT), norm(v)):.3f}  {v}")
EOF

echo
echo "=== s08 variants (native content, different decoding settings) ==="
SRC=$AC/baseline_outputs/final_v2/_native_src
for cfg in "steps50:50:0.7" "intel09:25:0.9"; do
  name=${cfg%%:*}; steps=$(echo $cfg | cut -d: -f2); ic=$(echo $cfg | cut -d: -f3)
  $PY "$AC/scripts/bridge_batch.py" --stretch-stage none --content-dir "$SRC" \
      --only s08.wav --diffusion-steps "$steps" --intelligibility-cfg-rate "$ic" \
      --out "$AC/baseline_outputs/s08_$name" 2>&1 | grep -E '\[ok\]|Error'
done
