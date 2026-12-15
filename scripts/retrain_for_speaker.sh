#!/bin/bash
# Retrain V2 CFM for a different JVS native speaker.
# Usage: bash retrain_for_speaker.sh jvs037 [steps] [ref-utt-index]
#
# IMPORTANT: --dataset-dir MUST be the speaker subdir, not paired_train/ root,
# because data/ft_dataset.py os.walk()s recursively and would mix speakers.
set -u
SPK=${1:?usage: retrain_for_speaker.sh <jvsXXX> [steps]}
STEPS=${2:-3000}
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
CORPUS=$AC/paired_train/${SPK}_native
RUN=ja_accent_${SPK}_${STEPS}
DST=$AC/checkpoints/${RUN}

echo "=== [1/3] corpus for $SPK ==="
$PY "$AC/scripts/build_train_corpus.py" --spk "$SPK" || exit 2
if [ ! -d "$CORPUS" ]; then echo "corpus missing: $CORPUS"; exit 3; fi

echo "=== [2/3] train $STEPS steps (run=$RUN) ==="
cd /mnt/d/自研模型/seed-vc || exit 4
mkdir -p checkpoints
[ -e checkpoints/hf_cache ] || ln -s /root/.cache/huggingface/hub checkpoints/hf_cache
$PY -u train_v2.py \
  --config configs/v2/vc_wrapper.yaml \
  --dataset-dir "$CORPUS" \
  --run-name "$RUN" \
  --batch-size 2 \
  --max-steps "$STEPS" \
  --max-epochs 1000 \
  --save-every 500 \
  --num-workers 0 \
  --train-cfm 2>&1 | tee "$AC/checkpoints/train_${RUN}.log" \
  | grep -E 'Saved|max steps|Error|Traceback'

echo "=== [3/3] archive ==="
mkdir -p "$DST"
cp -v runs/"$RUN"/CFM_epoch_*_step_*.pth "$DST"/
cp -v runs/"$RUN"/vc_wrapper.yaml "$DST"/
ls -la "$DST"
echo "next: evaluate with"
echo "  $PY $AC/scripts/run_baseline_eval.py --tag ${SPK} --ref-spk $SPK --cfm-ckpt $DST/CFM_epoch_*_step_*.pth --sources <wavs>"
