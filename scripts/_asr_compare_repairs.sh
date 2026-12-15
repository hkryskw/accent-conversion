#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1
W=/mnt/d/自研模型/accent-conversion/test_inbox/out/_work
mkdir -p "$W"

for tag in "original:VOICEACTRESS100_003_standard_take3.wav" \
           "replace:VOICEACTRESS100_003_standard_take3_pitchfix.wav" \
           "offset:VOICEACTRESS100_003_standard_take3_pitchfix_offset.wav"; do
  name="${tag%%:*}"
  f="${tag##*:}"
  out="$W/_asr_$name.json"
  rm -f "$out"
  /root/mlenv/bin/python scripts/asr_words_cli.py "$out" "samples/$f" >/dev/null 2>&1
  echo "--- $name ---"
  /root/ac-env/bin/python - "$out" <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
v = list(d.values())[0]
print("  text :", v.get("text"))
words = [w["word"] for w in v.get("words", [])]
print("  words:", "".join(words))
print("  含 など:", "など" in "".join(words) or "ナド" in "".join(words))
PY
done
