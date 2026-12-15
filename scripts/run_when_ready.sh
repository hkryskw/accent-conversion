#!/bin/bash
# Re-run baseline + fine-tuned evaluation on the user's real recordings.
# Usage: bash run_when_ready.sh [extra args for run_baseline_eval.py]
set -u
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
SHADOW="$AC/my_shadowing"
CKPT="$AC/checkpoints/ja_accent_v1/CFM_epoch_00015_step_01000.pth"

shopt -s nullglob
files=("$SHADOW"/*.wav "$SHADOW"/*.flac "$SHADOW"/*.mp3 "$SHADOW"/*.m4a)
if [ ${#files[@]} -eq 0 ]; then
  echo "my_shadowing 为空：请先把录音放到 $SHADOW"
  exit 2
fi
echo "找到 ${#files[@]} 个录音文件"

TRANSCRIPT_ARGS=()
if [ -f "$SHADOW/transcripts.json" ]; then
  TRANSCRIPT_ARGS=(--transcripts "$SHADOW/transcripts.json")
  echo "使用真值文稿: $SHADOW/transcripts.json"
else
  echo "未提供 transcripts.json → CER 采用 ASR(源) 伪标注"
fi

echo "=== baseline (zero-shot) ==="
$PY "$AC/scripts/run_baseline_eval.py" --tag real_baseline \
  --sources "${files[@]}" "${TRANSCRIPT_ARGS[@]}" "$@"

echo "=== finetuned ja_accent_v1 ==="
$PY "$AC/scripts/run_baseline_eval.py" --tag real_finetuned --cfm-ckpt "$CKPT" \
  --sources "${files[@]}" "${TRANSCRIPT_ARGS[@]}" "$@"

echo "=== comparison ==="
$PY "$AC/scripts/compare_eval.py" --tags real_baseline real_finetuned
