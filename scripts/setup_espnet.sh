#!/bin/bash
# Isolated ESPnet environment that REUSES the torch already installed in ac-env.
# ac-env itself is never modified.
set -e
VENV=/root/espnet-env
if [ ! -d "$VENV" ]; then
  /usr/bin/python3 -m venv --system-site-packages "$VENV"
fi
VPY="$VENV/bin/python"
"$VPY" -m pip install -q --upgrade pip wheel setuptools 2>&1 | tail -2
echo "=== installing espnet (this may take several minutes) ==="
"$VPY" -m pip install -q "espnet==202402" "parallel_wavegan==0.6.1" 2>&1 | tail -20
echo "=== versions ==="
"$VPY" -c "import torch, torchaudio; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"$VPY" -c "import espnet; print('espnet', espnet.__version__)" 2>&1 | tail -2
"$VPY" -c "import parallel_wavegan; print('pwg', parallel_wavegan.__version__)" 2>&1 | tail -2
