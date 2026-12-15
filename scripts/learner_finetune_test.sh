#!/bin/bash
# Speaker fine-tune on the learner (5 utts), evaluate on the held-out 5.
# Answers: does adapting the CFM to the learner raise cos, and what happens to F0?
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D16=$AC/my_shadowing_16k
CORPUS=$AC/paired_train/learner_ft
# 6 train / 4 test: Seed-VC's CFM hits a BatchNorm error on a trailing batch of size 1,
# so the training count must be divisible by --batch-size (2).
TRAIN=(s01.wav s02.wav s03.wav s05.wav s07.wav s09.wav)
TEST=(s04.wav s06.wav s08.wav s10.wav)

echo "=== [1/5] build corpus from the 5 TRAIN takes ==="
mkdir -p "$CORPUS"
for f in "${TRAIN[@]}"; do cp -f "$D16/$f" "$CORPUS/learner_$f"; done
ls -la "$CORPUS"

echo "=== [2/5] fine-tune CFM 500 steps (learner voice) ==="
cd /mnt/d/自研模型/seed-vc || exit 2
mkdir -p checkpoints
[ -e checkpoints/hf_cache ] || ln -s /root/.cache/huggingface/hub checkpoints/hf_cache
$PY -u train_v2.py \
  --config configs/v2/vc_wrapper.yaml \
  --dataset-dir "$CORPUS" \
  --run-name learner_ft500 \
  --batch-size 2 --max-steps 500 --max-epochs 1000 --save-every 250 \
  --num-workers 0 --train-cfm 2>&1 | tee "$AC/checkpoints/train_learner_ft500.log" \
  | grep -E 'Saved|max steps|Error|Traceback'
CKPT=$(ls runs/learner_ft500/CFM_epoch_*.pth 2>/dev/null | tail -1)
echo "ckpt=$CKPT"
[ -n "$CKPT" ] || { echo "NO_CKPT"; exit 3; }

echo "=== [3/5] bridge on the held-out 5 with the fine-tuned CFM ==="
$PY "$AC/scripts/bridge_batch.py" --stretch-stage pre --stretcher ffmpeg \
  --cfm-ckpt "/mnt/d/自研模型/seed-vc/$CKPT" --only "${TEST[@]}" \
  --out "$AC/baseline_outputs/bridge_ft500" 2>&1 | grep -E '\[ok\]|out ->'

echo "=== [4/5] F0 blend alpha=0.7 ==="
$PY "$AC/scripts/pitch_transfer_v2.py" --f0-base learner --alpha 0.7 \
  --conv-dir "$AC/baseline_outputs/bridge_ft500" \
  --out "$AC/baseline_outputs/bridge_ft500_f0" 2>&1 | grep -E '^s[0-9]|out ->'

echo "=== [5/5] metrics on held-out 5 ==="
$PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/bridge_ft500" \
  "$AC/baseline_outputs/bridge_ft500_f0" \
  --sources $(for f in "${TEST[@]}"; do echo -n "$D16/$f "; done) \
  --ref-dir "$D16" --out "$AC/baseline_outputs/spk_sim_ft500.json" 2>&1 | tail -4
echo "=== CER (held-out 5) ==="
$PY "$AC/scripts/cer_dir.py" --conv-dir "$AC/baseline_outputs/bridge_ft500_f0" \
  --native-dir /mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit 2>&1 \
  | grep -E '^s[0-9]|mean CER'
echo "=== F0 corr (held-out 5) ==="
$PY "$AC/scripts/paired_metrics.py" --conv-dir "$AC/baseline_outputs/bridge_ft500_f0" \
  --src-dir "$D16" \
  --native-dir /mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit \
  --mapping "$D16/mapping.json" \
  --out "$AC/baseline_outputs/paired_ft500_f0.json" 2>&1 | grep -E 'mean F0'
echo FT_EXPERIMENT_DONE
