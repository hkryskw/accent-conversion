#!/bin/bash
# Post-3000-step pipeline: archive -> full eval (with ASR) -> sweeps -> comparison.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D=/mnt/d/自研模型/test-audio-mono
SRCS=("$D/maccyarate.wav" "$D/nigate.wav" "$D/sb.wav" "$D/sogaikan.wav")
SRC_RUN=/mnt/d/自研模型/seed-vc/runs/ja_accent_v2_3000
DST=$AC/checkpoints/ja_accent_v2_3000

echo "=== [1/4] archive ==="
mkdir -p "$DST"
cp -v "$SRC_RUN"/CFM_epoch_00046_step_03000.pth "$DST"/
cp -v "$SRC_RUN"/vc_wrapper.yaml "$DST"/
ls -la "$DST"

echo "=== [2/4] full eval of 3000-step model (with ASR) ==="
$PY "$AC/scripts/run_baseline_eval.py" --tag finetuned3000 \
  --cfm-ckpt "$DST/CFM_epoch_00046_step_03000.pth" \
  --sources "${SRCS[@]}" 2>&1 | grep -E 'SUMMARY|mean_|ref_cer|conversions done|Error|Traceback|^tag|^model'

echo "=== [3/4] sweeps ==="
bash "$AC/scripts/sweeps.sh" 2>&1 | grep -vE '^\s*[0-9]+%|it/s|it\]'

echo "=== [4/4] comparison ==="
$PY "$AC/scripts/compare_eval.py" --tags baseline finetuned finetuned3000
echo "ALL DONE"
