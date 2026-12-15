#!/bin/bash
# Per-reference speaker similarity: each ref group compared to ITS OWN reference.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D=/mnt/d/自研模型/test-audio-mono
SRCS=("$D/maccyarate.wav" "$D/nigate.wav" "$D/sb.wav" "$D/sogaikan.wav")
JVS=/mnt/d/自研模型/jvs_ver1/jvs_ver1

for spk in jvs021 jvs031 jvs037 jvs042; do
  REF="$JVS/$spk/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav"
  echo "--- $spk vs its own reference ---"
  $PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/ref_$spk" \
    --sources "${SRCS[@]}" --ref "$REF" \
    --out "$AC/baseline_outputs/spk_sim_ref_$spk.json" 2>&1 | tail -4
done
echo PERREF_DONE
