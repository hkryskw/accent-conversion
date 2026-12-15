#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py \
  && echo COMPILE_OK

echo "=== 修复（不改语速）==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav \
    --utt VOICEACTRESS100_003 --engine world \
    --out samples/take3_fix_nospeed.wav 2>&1 \
  | grep -E 'r_before|r_after|final_dur|轮廓相关|音高基准'

echo
echo "=== 修复 + 提速到母语语速 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav \
    --utt VOICEACTRESS100_003 --engine world --tempo-native \
    --out samples/take3_fix_speed.wav 2>&1 \
  | grep -E 'r_before|r_after|final_dur|tempo|native_s|轮廓相关|音高基准'

echo
echo "=== 时长对比 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, soundfile as sf
db = json.load(open("dataset/jvs_sentence_duration.json", encoding="utf-8"))
base = db["VOICEACTRESS100_003"]["median_s"]
for name, p in (("原声", "samples/VOICEACTRESS100_003_standard_take3.wav"),
                ("修复(不改速)", "samples/take3_fix_nospeed.wav"),
                ("修复+提速", "samples/take3_fix_speed.wav")):
    d = sf.info(p).duration
    print(f"  {name:14} {d:6.2f}s   相对母语 {d/base:5.2f}x")
print(f"  {'母语中位':14} {base:6.2f}s")
PY
