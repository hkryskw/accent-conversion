#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py \
  && echo COMPILE_OK

mkdir -p samples/AB_tempo
# strength 0 = no speed change, 0.6 = default, 1.0 = exactly native
for st in 0.0 0.6 1.0; do
  tag=$(printf 's%.1f' "$st")
  echo "--- tempo-strength=$st ---"
  /root/ac-env/bin/python -u scripts/sentence_repair.py \
      --wav samples/VOICEACTRESS100_003_standard_take3.wav \
      --utt VOICEACTRESS100_003 --engine world --tempo-native \
      --tempo-strength "$st" \
      --out "samples/AB_tempo/${tag}.wav" 2>&1 \
    | grep -E '轮廓相关|applied|after_s|final_dur' | sed 's/^ */    /'
done

echo
echo "=== 汇总 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, os, soundfile as sf
db = json.load(open("dataset/jvs_sentence_duration.json", encoding="utf-8"))
base = db["VOICEACTRESS100_003"]["median_s"]
print(f"  母语中位时长 {base:.2f}s")
for f in ("s0.0.wav", "s0.6.wav", "s1.0.wav"):
    p = os.path.join("samples/AB_tempo", f)
    if os.path.exists(p):
        d = sf.info(p).duration
        print(f"  {f:10} {d:6.2f}s  相对母语 {d/base:5.2f}x")
PY
