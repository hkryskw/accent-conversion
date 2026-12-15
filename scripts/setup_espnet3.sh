#!/bin/bash
set -u
VENV=/root/espnet-env
VPY="$VENV/bin/python"
echo "=== pinning numpy / scipy / typeguard inside the venv ==="
"$VPY" -m pip install -q "numpy==1.23.5" "scipy==1.10.1" "typeguard==2.13.3" 2>&1 | tail -5
echo "=== versions ==="
"$VPY" -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
echo "=== import test ==="
"$VPY" -c "
from espnet2.bin.tts_inference import Text2Speech
print('Text2Speech OK')
" 2>&1 | tail -5
