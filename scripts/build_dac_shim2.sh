#!/bin/bash
set -u
SP=/root/ac-env/lib/python3.10/site-packages
REPO=/mnt/d/自研模型/seed-vc
echo "=== layers.py imports ==="
head -10 "$SP/dac/nn/layers.py"
cp -f "$SP/dac/nn/layers.py" "$REPO/dac/nn/layers.py"
cd "$REPO" && /root/ac-env/bin/python -c "from dac.nn.quantize import VectorQuantize; print('SHIM_OK', VectorQuantize)"
