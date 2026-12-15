#!/bin/bash
# Alpha sweep for F0 blending: log-F0 = alpha*pred + (1-alpha)*observed.
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion

for a in 0.3 0.5 0.7; do
  tag="a${a}"
  echo "######## alpha=$a ########"
  $PY "$AC/scripts/pitch_transfer_v2.py" --f0-base learner --alpha "$a" \
      --out "$AC/baseline_outputs/bridge_v6_$tag" 2>&1 \
      | grep -E '^s[0-9]|out ->' | tail -3
done
echo SWEEP_GENERATED
