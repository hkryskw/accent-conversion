#!/bin/bash
# Phase 3 evaluation: zero-shot baseline and fine-tuned V2, same sources/ref/params.
set -u
PY=/root/ac-env/bin/python
S=/mnt/d/自研模型/accent-conversion/scripts/run_baseline_eval.py
OUT=/mnt/d/自研模型/accent-conversion/baseline_outputs
SRC1=/mnt/d/自研模型/test-audio-mono/maccyarate.wav
SRC2=/mnt/d/自研模型/test-audio-mono/nigate.wav
SRC3=/mnt/d/自研模型/test-audio-mono/sb.wav
SRC4=/mnt/d/自研模型/test-audio-mono/sogaikan.wav
CKPT=/mnt/d/自研模型/accent-conversion/checkpoints/ja_accent_v1/CFM_epoch_00015_step_01000.pth

echo "############ BASELINE (zero-shot) ############"
$PY "$S" --tag baseline --sources "$SRC1" "$SRC2" "$SRC3" "$SRC4" 2>&1 | tee "$OUT/log_baseline.txt" | grep -vE '^\s*[0-9]+%|it/s|it\]' | tail -30

echo "############ FINETUNED ############"
$PY "$S" --tag finetuned --cfm-ckpt "$CKPT" --sources "$SRC1" "$SRC2" "$SRC3" "$SRC4" 2>&1 | tee "$OUT/log_finetuned.txt" | grep -vE '^\s*[0-9]+%|it/s|it\]' | tail -30

echo "############ FILES ############"
ls -la "$OUT"
