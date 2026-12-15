#!/bin/bash
# Can cos(learner) go higher? Sweep similarity-cfg-rate and measure timbre + F0
# BEFORE and AFTER the F0 blending, so the two effects are separable.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D16=$AC/my_shadowing_16k
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)

for s in 0.85 1.0; do
  tag="s${s/./}"
  echo "######## VC with similarity-cfg-rate=$s ########"
  $PY "$AC/scripts/bridge_batch.py" --stretch-stage pre --stretcher ffmpeg \
      --similarity-cfg-rate "$s" --out "$AC/baseline_outputs/bridge_$tag" 2>&1 \
      | grep -E '\[ok\]|out ->' | tail -3

  echo "---- cos BEFORE pitch change ($tag) ----"
  $PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/bridge_$tag" \
      --sources "${SRCS[@]}" --ref-dir "$D16" \
      --out "$AC/baseline_outputs/spk_sim_${tag}_pre.json" 2>&1 | tail -2

  echo "---- pitch alpha=0.7 ----"
  $PY "$AC/scripts/pitch_transfer_v2.py" --f0-base learner --alpha 0.7 \
      --conv-dir "$AC/baseline_outputs/bridge_$tag" \
      --out "$AC/baseline_outputs/bridge_v6_${tag}_a0.7" 2>&1 | tail -2

  echo "---- cos AFTER pitch change + F0 ----"
  $PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/bridge_v6_${tag}_a0.7" \
      --sources "${SRCS[@]}" --ref-dir "$D16" \
      --out "$AC/baseline_outputs/spk_sim_${tag}_post.json" 2>&1 | tail -2
  $PY "$AC/scripts/paired_metrics.py" --conv-dir "$AC/baseline_outputs/bridge_v6_${tag}_a0.7" \
      --src-dir "$D16" --native-dir /mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit \
      --mapping "$D16/mapping.json" \
      --out "$AC/baseline_outputs/paired_v6_${tag}_a0.7.json" 2>&1 | grep -E 'mean F0'
done
echo SIM_SWEEP_DONE
