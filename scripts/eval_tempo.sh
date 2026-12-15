#!/bin/bash
# Tempo normalisation test: user speech is ~1.32x slower than the native speaker.
# style OFF (content-safe) + length-adjust 0.76 to match native speaking rate.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
S=$AC/scripts/run_baseline_eval.py
D16=$AC/my_shadowing_16k
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)
TRANS=$D16/transcripts.json
REF=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_050.wav

echo "############ D: style=OFF + length-adjust 0.76 (native tempo) ############"
$PY "$S" --tag real10_nostyle_tempo --seed 1234 --ref-utt-wav "$REF" --no-convert-style \
  --length-adjust 0.76 \
  --transcripts "$TRANS" --sources "${SRCS[@]}" 2>&1 \
  | grep -E '^mean_|^tag|conversions done|Error|Traceback'
echo TEMPO_DONE
