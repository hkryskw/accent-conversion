#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

echo "=== compile ==="
/root/ac-env/bin/python -m py_compile scripts/*.py && echo COMPILE_OK

echo
echo "=== 既有回归测试 ==="
/root/ac-env/bin/python scripts/test_phase2_mora.py 2>&1 | tail -2
/root/ac-env/bin/python scripts/test_accent_nucleus.py 2>&1 | tail -2
/root/ac-env/bin/python scripts/tempo_align.py --self-test 2>&1 | tail -2

echo
echo "=== 003 复测（tier 2，必须仍是 r=0.797 / 阈值 0.870）==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_003 \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav 2>&1 \
  | grep -E '标准来源|轮廓相关系数'

echo
echo "=== 同一条音频、同一文本，但走 tier 3（无 --utt）==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --text 'コンピュータゲームのメーカーや、業界団体などに関連する人物のカテゴリ。' \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav 2>&1 \
  | grep -E '标准来源|轮廓相关系数|标准的降点'

echo
echo "=== tier 1：短孤立词应走词级 ==="
for f in "test_inbox/tamago_correct.wav:たまご" "test_inbox/kokoro_correct.wav:こころ" \
         "test_inbox/橋.wav:橋"; do
  w="${f%%:*}"; t="${f##*:}"
  echo "  --- $t ---"
  /root/ac-env/bin/python -u scripts/sentence_standard.py check \
      --text "$t" --wav "$w" 2>&1 \
    | grep -E '路由|词级对照|提示|中高|平板|頭高|尾高' | head -6
done

echo
echo "=== 全链路：任意长句 check + repair ==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --text 'まえにすすんでください' \
    --wav 'test_inbox/前に進んでください.wav' 2>&1 \
  | grep -E '标准来源|轮廓相关系数'
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --text 'まえにすすんでください' \
    --wav 'test_inbox/前に進んでください.wav' \
    --out samples/maeni_fixed.wav 2>&1 \
  | grep -E '标准来源|r_before|r_after'
