#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

# stage a take whose basename matches a template id, plus its transcript
cp -f samples/VOICEACTRESS100_003_standard_take3.wav \
      "test_inbox/VOICEACTRESS100_003.wav"
printf 'コンピュータゲームのメーカーや、業界団体などに関連する人物のカテゴリ。' \
  > "test_inbox/VOICEACTRESS100_003.txt"

/root/ac-env/bin/python -u scripts/process_inbox.py --only VOICEACTRESS100_003 2>&1 \
  | grep -E '文本|モーラ|ref|fixed|report|Traceback|Error'

echo
echo "=== 产物 ==="
ls -la test_inbox/out/VOICEACTRESS100_003* 2>&1

# cleanup the staged input so the inbox stays as the user left it
rm -f "test_inbox/VOICEACTRESS100_003.wav" "test_inbox/VOICEACTRESS100_003.txt"
