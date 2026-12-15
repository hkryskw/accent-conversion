#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_standard.py scripts/sentence_repair.py \
  && echo COMPILE_OK

echo "=== tier 3 现在是矫正模式：不应出现 通过/不通过 ==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --text 'まえにすすんでください' --wav 'test_inbox/前に進んでください.wav' 2>&1 \
  | grep -E '标准来源|偏离|符合标准|偏离标准'

echo
echo "=== tier 2 仍保留判定（原生模板，91% 母语公平性）==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_003 \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav 2>&1 \
  | grep -E '标准来源|轮廓相关系数'

echo
echo "=== 修复：F0 尖峰是否已剔除（003_take1）==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take1.wav --utt VOICEACTRESS100_003 \
    --engine world --tempo-native --out samples/_spike_test.wav 2>&1 \
  | grep -E 'r_before|r_after|base_hz|target_median'

echo
echo "=== 修复前后 F0 极值（尖峰应消失）==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import numpy as np, pyworld as pw, soundfile as sf
for tag, p in (("原声", "samples/VOICEACTRESS100_003_standard_take1.wav"),
               ("修复后", "samples/_spike_test.wav")):
    y, sr = sf.read(p, dtype="float64")
    if y.ndim > 1: y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
    v = f0[f0 > 0]
    print(f"  {tag:6} F0 中位 {np.median(v):6.1f} Hz   最大值 {v.max():6.1f} Hz   "
          f"99分位 {np.percentile(v,99):6.1f} Hz")
PY
