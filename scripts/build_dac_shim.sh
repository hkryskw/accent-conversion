#!/bin/bash
set -u
SP=/root/ac-env/lib/python3.10/site-packages
REPO=/mnt/d/自研模型/seed-vc
echo "=== dac/nn/quantize.py imports ==="
head -12 "$SP/dac/nn/quantize.py"
echo "=== dac/nn/__init__.py ==="
cat "$SP/dac/nn/__init__.py"
echo "=== build shim ==="
mkdir -p "$REPO/dac/nn"
cat > "$REPO/dac/__init__.py" <<'EOF'
"""Minimal local shim so Seed-VC V1's length_regulator can import VectorQuantize
without pulling in the whole descript-audiotools dependency chain."""
EOF
cat > "$REPO/dac/nn/__init__.py" <<'EOF'
EOF
cp "$SP/dac/nn/quantize.py" "$REPO/dac/nn/quantize.py"
echo "=== import test from repo dir ==="
cd "$REPO" && /root/ac-env/bin/python -c "from dac.nn.quantize import VectorQuantize; print('SHIM_OK', VectorQuantize)"
