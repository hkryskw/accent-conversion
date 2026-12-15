#!/bin/bash
# Ablation on the 10 real recordings (real transcripts): is the AR style path
# (--convert-style) what damages intelligibility?
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
S=$AC/scripts/run_baseline_eval.py
D16=$AC/my_shadowing_16k
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)
TRANS=$D16/transcripts.json
REF=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_050.wav

echo "############ A: convert_style=FALSE (timbre only) ############"
$PY "$S" --tag real10_nostyle --seed 1234 --ref-utt-wav "$REF" --no-convert-style \
  --transcripts "$TRANS" --sources "${SRCS[@]}" 2>&1 \
  | grep -E '^mean_|^tag|conversions done|Error|Traceback'

echo "############ B: convert_style=TRUE, intelligibility-cfg-rate=0.9 ############"
$PY "$S" --tag real10_int09 --seed 1234 --ref-utt-wav "$REF" --convert-style \
  --intelligibility-cfg-rate 0.9 \
  --transcripts "$TRANS" --sources "${SRCS[@]}" 2>&1 \
  | grep -E '^mean_|^tag|conversions done|Error|Traceback'

echo "############ comparison ############"
$PY "$AC/scripts/compare_eval.py" \
  --tags real10_baseline real10_nostyle real10_int09 real10_ft1000 \
  --out "$AC/baseline_outputs/comparison_real10_ablation.md"
echo ABLATION_DONE
