#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py scripts/psola.py \
  && echo COMPILE_OK
for eng in psola world; do
  echo "--- engine=$eng ---"
  /root/ac-env/bin/python -u scripts/sentence_repair.py \
      --wav samples/VOICEACTRESS100_003_standard_take3.wav \
      --utt VOICEACTRESS100_003 --engine "$eng" \
      --out "samples/take3_fix_${eng}.wav" 2>&1 \
    | grep -E 'r_before|r_after|轮廓相关|音高基准|ERROR|Traceback|Error'
done
echo
echo "=== 文件大小（同内容，PSOLA 不重建包络）==="
ls -la samples/take3_fix_*.wav
