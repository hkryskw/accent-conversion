#!/bin/bash
# Real-CER evaluation on the 10 shadowing takes (ground-truth transcripts available).
# Reference changed to sentence 050 so it does not overlap the evaluated sentences 1-10.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
S=$AC/scripts/run_baseline_eval.py
D16=$AC/my_shadowing_16k
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)
TRANS=$D16/transcripts.json
REF_JVS=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_050.wav

echo "############ baseline (zero-shot V2), REAL transcripts, ref=utt050 ############"
$PY "$S" --tag real10_baseline --seed 1234 --ref-utt-wav "$REF_JVS" \
  --transcripts "$TRANS" --sources "${SRCS[@]}" 2>&1 \
  | grep -E 'SUMMARY|^mean_|^tag|conversions done|ref_cer|Error|Traceback'

echo "############ fine-tuned 1000 steps, REAL transcripts, ref=utt050 ############"
$PY "$S" --tag real10_ft1000 --seed 1234 --ref-utt-wav "$REF_JVS" \
  --cfm-ckpt "$AC/checkpoints/ja_accent_v1/CFM_epoch_00015_step_01000.pth" \
  --transcripts "$TRANS" --sources "${SRCS[@]}" 2>&1 \
  | grep -E 'SUMMARY|^mean_|^tag|conversions done|ref_cer|Error|Traceback'

echo "############ comparison ############"
$PY "$AC/scripts/compare_eval.py" --tags real10_baseline real10_ft1000 \
  --out "$AC/baseline_outputs/comparison_real10.md"
echo REAL10_DONE
