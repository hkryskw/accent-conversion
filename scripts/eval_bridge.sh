#!/bin/bash
# Evaluate bridge v1 against the learner original and the upper bound.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
D16=$AC/my_shadowing_16k
JVS1=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit
SRCS=("$D16"/s01.wav "$D16"/s02.wav "$D16"/s03.wav "$D16"/s04.wav "$D16"/s05.wav \
      "$D16"/s06.wav "$D16"/s07.wav "$D16"/s08.wav "$D16"/s09.wav "$D16"/s10.wav)

echo "######## bridge v1: CER (real transcripts) ########"
$PY "$AC/scripts/cer_dir.py" --conv-dir "$AC/baseline_outputs/bridge_v1" \
    --native-dir "$JVS1" 2>&1 | grep -E '^s[0-9]|mean CER'

echo "######## bridge v1: prosody vs native jvs001 ########"
$PY "$AC/scripts/paired_metrics.py" --conv-dir "$AC/baseline_outputs/bridge_v1" \
    --src-dir "$D16" --native-dir "$JVS1" --mapping "$D16/mapping.json" \
    --out "$AC/baseline_outputs/paired_bridge_v1.json" 2>&1 | grep -E 'mean F0|mean duration'

echo "######## bridge v1: tempo actually achieved (before VC) ########"
$PY - <<'EOF'
import json, os
p = "/mnt/d/自研模型/accent-conversion/baseline_outputs/bridge_v1/plan.json"
plans = json.load(open(p, encoding="utf-8"))
print(f"{'file':10}{'pred_s':>8}{'target_s':>9}{'actual_s':>9}{'ratio':>7}")
for x in plans:
    print(f"{x['name']:10}{x['pred_ms_cal']/1000:>8.2f}{x['target_s']:>9.2f}"
          f"{x['actual_s']:>9.2f}{x['ratio']:>7.3f}")
EOF

echo "######## bridge v1: timbre similarity to the learner ########"
$PY "$AC/scripts/spk_sim.py" --roots "$AC/baseline_outputs/bridge_v1" \
    --sources "${SRCS[@]}" --ref-dir "$D16" \
    --out "$AC/baseline_outputs/spk_sim_bridge_v1.json" 2>&1 | tail -5
echo BRIDGE_EVAL_DONE
