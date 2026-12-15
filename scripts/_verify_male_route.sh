#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

echo "=== 男声母语者 (jvs001) 读 003 ==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check --utt VOICEACTRESS100_003 \
    --wav "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_003.wav" \
    2>&1 | grep -E '声线|标准来源|轮廓相关系数'

echo
echo "=== 你自己的男声 take3（必须仍是 0.797）==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check --utt VOICEACTRESS100_003 \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav 2>&1 \
  | grep -E '声线|标准来源|轮廓相关系数'

echo
echo "=== 既有回归 ==="
/root/ac-env/bin/python scripts/test_phase2_mora.py 2>&1 | tail -2
/root/ac-env/bin/python scripts/test_accent_nucleus.py 2>&1 | tail -2
