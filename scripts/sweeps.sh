#!/bin/bash
# Two sweeps, run AFTER training finishes (GPU is exclusive).
#  1) timbre: similarity-cfg-rate 0.3 / 0.5 / 0.7 with the 3000-step model, ref=jvs031
#  2) reference voice: 4 male JVS speakers with the pretrained model (fair voice comparison)
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
S=$AC/scripts/run_baseline_eval.py
D=/mnt/d/自研模型/test-audio-mono
SRCS=("$D/maccyarate.wav" "$D/nigate.wav" "$D/sb.wav" "$D/sogaikan.wav")
CKPT=$AC/checkpoints/ja_accent_v2_3000/CFM_epoch_*.pth

echo "############ SWEEP 1: timbre similarity-cfg-rate (3000-step model) ############"
for c in 0.3 0.5 0.7; do
  echo "--- cfg $c ---"
  $PY "$S" --tag "timbre_$c" --cfm-ckpt $CKPT --similarity-cfg-rate "$c" \
      --skip-asr --sources "${SRCS[@]}" 2>&1 | grep -E 'SUMMARY|mean_|conversions done|Error|Traceback'
done

echo "############ SWEEP 2: reference voice (pretrained model) ############"
for spk in jvs037 jvs042 jvs021 jvs031; do
  echo "--- ref $spk ---"
  $PY "$S" --tag "ref_$spk" --ref-spk "$spk" --skip-asr \
      --sources "${SRCS[@]}" 2>&1 | grep -E 'SUMMARY|mean_|conversions done|Error|Traceback'
done

echo "############ SPEAKER SIMILARITY ############"
$PY "$AC/scripts/spk_sim.py" \
  --roots "$AC/baseline_outputs/timbre_0.3" "$AC/baseline_outputs/timbre_0.5" \
          "$AC/baseline_outputs/timbre_0.7" "$AC/baseline_outputs/finetuned" \
  --sources "${SRCS[@]}" \
  --ref /mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav \
  --out "$AC/baseline_outputs/spk_sim_timbre.json"

echo "done"
