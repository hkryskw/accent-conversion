#!/bin/bash
# Map the cos/F0 trade-off for the speaker-fine-tuned model:
# does a stronger F0 blend recover F0 without giving back the cos gain?
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D16=$AC/my_shadowing_16k
JVS1=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit
SRCS=("$D16/s04.wav" "$D16/s06.wav" "$D16/s08.wav" "$D16/s10.wav")

for a in 0.9 1.0; do
  tag="ft500_a${a/./}"
  echo "######## fine-tuned, alpha=$a ########"
  $PY "$AC/scripts/pitch_transfer_v2.py" --f0-base learner --alpha "$a" \
      --conv-dir "$AC/baseline_outputs/bridge_ft500" \
      --out "$AC/baseline_outputs/bridge_$tag" 2>&1 | tail -2
  $PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/bridge_$tag" \
      --sources "${SRCS[@]}" --ref-dir "$D16" \
      --out "$AC/baseline_outputs/spk_sim_$tag.json" 2>&1 | tail -2
  $PY "$AC/scripts/paired_metrics.py" --conv-dir "$AC/baseline_outputs/bridge_$tag" \
      --src-dir "$D16" --native-dir "$JVS1" --mapping "$D16/mapping.json" \
      --out "$AC/baseline_outputs/paired_$tag.json" 2>&1 | grep -E 'mean F0'
done
echo FT_ALPHA_DONE
