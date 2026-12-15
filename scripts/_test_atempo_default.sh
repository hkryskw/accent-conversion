#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

echo "=== compile ==="
/root/ac-env/bin/python -m py_compile scripts/tempo_align.py scripts/sentence_repair.py \
    scripts/process_inbox.py && echo COMPILE_OK

echo
echo "=== tempo_align 自检（atempo 默认后仍需保持音高）==="
/root/ac-env/bin/python scripts/tempo_align.py --self-test 2>&1 | tail -3

echo
echo "=== 端到端：process_inbox 产出 _fixed（WORLD + atempo）==="
cp -f samples/VOICEACTRESS100_003_standard_take3.wav "test_inbox/VOICEACTRESS100_003.wav"
printf 'コンピュータゲームのメーカーや、業界団体などに関連する人物のカテゴリ。' \
  > "test_inbox/VOICEACTRESS100_003.txt"
/root/ac-env/bin/python -u scripts/process_inbox.py --only VOICEACTRESS100_003 2>&1 \
  | grep -E '文本|モーラ|ref|fixed|report|Traceback|Error'

echo
echo "=== 结果核对 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, os, soundfile as sf
base = json.load(open("dataset/jvs_sentence_duration.json"))["VOICEACTRESS100_003"]["median_s"]
p = "test_inbox/out/VOICEACTRESS100_003_fixed.wav"
if os.path.exists(p):
    d = sf.info(p).duration
    print(f"  _fixed          {d:6.2f}s   相对母语 {d/base:5.2f}x")
print(f"  {'母语中位':14} {base:6.2f}s")
print(f"  {'原声':14} {sf.info('samples/VOICEACTRESS100_003_standard_take3.wav').duration:6.2f}s")
PY
/root/ac-env/bin/python scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_003 \
    --wav test_inbox/out/VOICEACTRESS100_003_fixed.wav 2>&1 \
  | grep -E '轮廓相关系数|降点诊断|第.*拍后'

rm -f "test_inbox/VOICEACTRESS100_003.wav" "test_inbox/VOICEACTRESS100_003.txt"
