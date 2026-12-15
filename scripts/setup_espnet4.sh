#!/bin/bash
set -u
VENV=/root/espnet-env
VPY="$VENV/bin/python"
echo "=== installing known ESPnet deps ==="
"$VPY" -m pip install -q "h5py" "librosa==0.9.2" "soundfile" "pysptk" "fastdtw" "jamo" \
  "gdown" "pyworld" "pypinyin" "zhon" 2>&1 | tail -6
echo "=== probing ==="
for i in $(seq 1 20); do
  out=$("$VPY" -c "from espnet2.bin.tts_inference import Text2Speech" 2>&1)
  if [ $? -eq 0 ]; then echo "TEXTTOSPEECH OK"; break; fi
  miss=$(echo "$out" | grep -oP "No module named '\K[^'.]+" | head -1)
  echo "round $i missing: ${miss:-none} | $(echo "$out" | tail -1)"
  [ -z "$miss" ] && { echo "$out" | tail -6; break; }
  pkg="$miss"
  case "$miss" in
    yaml) pkg="pyyaml" ;;
    sklearn) pkg="scikit-learn" ;;
    kaldiio) pkg="kaldiio" ;;
    configargparse) pkg="ConfigArgParse" ;;
    humanfriendly) pkg="humanfriendly" ;;
    _soundfile) pkg="soundfile" ;;
  esac
  "$VPY" -m pip install -q "$pkg" 2>&1 | tail -2 || { echo "FAILED $pkg"; break; }
done
"$VPY" -c "
from espnet2.bin.tts_inference import Text2Speech
import numpy, scipy, librosa
print('OK numpy', numpy.__version__, 'scipy', scipy.__version__, 'librosa', librosa.__version__)
" 2>&1 | tail -3
