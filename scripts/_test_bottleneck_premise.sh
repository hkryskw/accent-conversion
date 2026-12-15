#!/usr/bin/env bash
# Test the premise of the information-bottleneck route using what we already have.
#
# Seed-VC V1 IS exactly that architecture (content features + speaker timbre + Flow Matching
# vocoder). If its content encoder already "washes out" accent, then running the user's
# accented take through it should produce a contour closer to the native template than the
# original was. If the accent score does NOT improve, the premise fails for this data --
# at zero training cost.
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

cp -f samples/VOICEACTRESS100_003_standard_take3.wav \
      "test_inbox/VOICEACTRESS100_003.wav"
printf 'コンピュータゲームのメーカーや、業界団体などに関連する人物のカテゴリ。' \
  > "test_inbox/VOICEACTRESS100_003.txt"

echo "=== 生成 Seed-VC 输出（旧 _keep 路径，即内容瓶颈+音色+声码器）==="
/root/ac-env/bin/python -u scripts/process_inbox.py \
    --only VOICEACTRESS100_003 --with-tts-reference 2>&1 \
  | grep -E 'ref|fixed|report|Traceback|Error'

echo
echo "=== 重音得分对比 ==="
for f in "test_inbox/out/VOICEACTRESS100_003_raw.wav" \
         "test_inbox/out/VOICEACTRESS100_003_ref_keep.wav" \
         "test_inbox/out/VOICEACTRESS100_003_ref_tts.wav" \
         "test_inbox/out/VOICEACTRESS100_003_fixed.wav"; do
  if [ -f "$f" ]; then
    printf '%-58s ' "$(basename "$f")"
    /root/ac-env/bin/python scripts/sentence_standard.py check \
        --utt VOICEACTRESS100_003 --wav "$f" 2>&1 \
      | grep -E '轮廓相关系数' | sed 's/^ *//'
  fi
done

rm -f "test_inbox/VOICEACTRESS100_003.wav" "test_inbox/VOICEACTRESS100_003.txt"
