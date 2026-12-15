#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
echo "=== force typeguard 2.13.3 ==="
"$VPY" -m pip install -q "typeguard==2.13.3" 2>&1 | tail -3
"$VPY" -c "import typeguard, sys; print('typeguard', typeguard.__version__, typeguard.__file__)"
echo "=== import test ==="
"$VPY" -c "
from espnet2.bin.tts_inference import Text2Speech
print('TEXTTOSPEECH OK')
" 2>&1 | tail -6
