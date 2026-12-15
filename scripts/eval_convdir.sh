#!/bin/bash
# Evaluate any converted-audio dir against real transcripts + native jvs001 prosody.
# Usage: bash eval_convdir.sh <dir-name-under-baseline_outputs> [tag]
set -u
DIRNAME=${1:?usage: eval_convdir.sh <dir> [tag]}
TAG=${2:-$DIRNAME}
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D16=$AC/my_shadowing_16k
JVS1=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)

echo "######## $TAG: CER ########"
$PY "$AC/scripts/cer_dir.py" --conv-dir "$AC/baseline_outputs/$DIRNAME" \
    --native-dir "$JVS1" 2>&1 | grep -E '^s[0-9]|mean CER'

echo "######## $TAG: prosody vs native jvs001 ########"
$PY "$AC/scripts/paired_metrics.py" --conv-dir "$AC/baseline_outputs/$DIRNAME" \
    --src-dir "$D16" --native-dir "$JVS1" --mapping "$D16/mapping.json" \
    --out "$AC/baseline_outputs/paired_$TAG.json" 2>&1 | grep -E 'mean F0|mean duration'

echo "######## $TAG: timbre similarity to learner ########"
$PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/$DIRNAME" \
    --sources "${SRCS[@]}" --ref-dir "$D16" \
    --out "$AC/baseline_outputs/spk_sim_$TAG.json" 2>&1 | tail -3
echo "DONE $TAG"
