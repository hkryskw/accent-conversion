#!/bin/bash
# Evaluate the upper-bound synthesis: CER, prosody match to native (jvs001), timbre match to user.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D16=$AC/my_shadowing_16k
JVS1=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)

for v in noshift shift; do
  echo "######## VARIANT $v ########"
  echo "--- CER (real transcripts) ---"
  $PY "$AC/scripts/cer_dir.py" --conv-dir "$AC/baseline_outputs/upper_bound_$v" \
      --native-dir "$JVS1" 2>&1 | grep -E '^s[0-9]|mean CER'
  echo "--- prosody vs native jvs001 (same sentence) ---"
  $PY "$AC/scripts/paired_metrics.py" --conv-dir "$AC/baseline_outputs/upper_bound_$v" \
      --src-dir "$D16" --native-dir "$JVS1" --mapping "$D16/mapping.json" \
      --out "$AC/baseline_outputs/paired_upper_bound_$v.json" 2>&1 | grep -E 'mean F0|mean duration'
done

echo "######## TIMBRE (cos to the learner's own recording) ########"
$PY "$AC/scripts/spk_sim.py" \
  --roots "$AC/baseline_outputs/upper_bound_noshift" "$AC/baseline_outputs/upper_bound_shift" \
  --sources "${SRCS[@]}" --ref-dir "$D16" \
  --out "$AC/baseline_outputs/spk_sim_upper_bound.json" 2>&1 | tail -8
echo UPPER_BOUND_EVAL_DONE
