#!/bin/bash
# Seeded re-evaluation so baseline / 1000-step / 3000-step are comparable.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D=/mnt/d/自研模型/test-audio-mono
SRCS=("$D/maccyarate.wav" "$D/nigate.wav" "$D/sb.wav" "$D/sogaikan.wav")
REF=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav

echo "############ SEEDED baseline ############"
$PY "$AC/scripts/run_baseline_eval.py" --tag seed_baseline --seed 1234 \
  --sources "${SRCS[@]}" 2>&1 | grep -E 'SUMMARY|^mean_|^tag|conversions done|Error'

echo "############ SEEDED 1000-step ############"
$PY "$AC/scripts/run_baseline_eval.py" --tag seed_ft1000 --seed 1234 \
  --cfm-ckpt "$AC/checkpoints/ja_accent_v1/CFM_epoch_00015_step_01000.pth" \
  --sources "${SRCS[@]}" 2>&1 | grep -E 'SUMMARY|^mean_|^tag|conversions done|Error'

echo "############ SEEDED 3000-step ############"
$PY "$AC/scripts/run_baseline_eval.py" --tag seed_ft3000 --seed 1234 \
  --cfm-ckpt "$AC/checkpoints/ja_accent_v2_3000/CFM_epoch_00046_step_03000.pth" \
  --sources "${SRCS[@]}" 2>&1 | grep -E 'SUMMARY|^mean_|^tag|conversions done|Error'

echo "############ COMPARISON ############"
$PY "$AC/scripts/compare_eval.py" --tags seed_baseline seed_ft1000 seed_ft3000 \
  --out "$AC/baseline_outputs/comparison_seeded.md"

echo "############ SPEAKER SIMILARITY ############"
$PY "$AC/scripts/spk_sim.py" \
  --roots "$AC/baseline_outputs/seed_baseline" "$AC/baseline_outputs/seed_ft1000" \
          "$AC/baseline_outputs/seed_ft3000" "$AC/baseline_outputs/timbre_0.3" \
          "$AC/baseline_outputs/timbre_0.5" "$AC/baseline_outputs/ref_jvs021" \
          "$AC/baseline_outputs/ref_jvs037" "$AC/baseline_outputs/ref_jvs042" \
  --sources "${SRCS[@]}" --ref "$REF" \
  --out "$AC/baseline_outputs/spk_sim.json"
echo SEEDED_DONE
