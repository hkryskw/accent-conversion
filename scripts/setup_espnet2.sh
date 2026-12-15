#!/bin/bash
# Make the espnet venv see ac-env's packages (torch, numpy, pyopenjtalk, ...) without
# reinstalling them, then install ESPnet itself.
set -u
VENV=/root/espnet-env
VPY="$VENV/bin/python"
SP="$VENV/lib/python3.10/site-packages"

echo "/root/ac-env/lib/python3.10/site-packages" > "$SP/acenv.pth"
echo "=== torch visible? ==="
"$VPY" -c "import torch, torchaudio, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "=== installing espnet without deps ==="
"$VPY" -m pip install -q --no-deps "espnet==202402" 2>&1 | tail -5

echo "=== probing missing modules ==="
for i in $(seq 1 25); do
  out=$("$VPY" -c "import espnet2.bin.tts_inference" 2>&1)
  if [ $? -eq 0 ]; then echo "IMPORT OK"; break; fi
  miss=$(echo "$out" | grep -oP "(No module named |ModuleNotFoundError: )'\K[^'.]+" | head -1)
  [ -z "$miss" ] && miss=$(echo "$out" | grep -oP "No module named '\K[^'.]+" | head -1)
  echo "round $i missing: ${miss:-none}  | $(echo "$out" | tail -1)"
  [ -z "$miss" ] && break
  pkg="$miss"
  case "$miss" in
    yaml) pkg="pyyaml" ;;
    sklearn) pkg="scikit-learn" ;;
    kaldiio) pkg="kaldiio" ;;
    configargparse) pkg="ConfigArgParse" ;;
    humanfriendly) pkg="humanfriendly" ;;
    ci_sdr) pkg="ci_sdr" ;;
  esac
  "$VPY" -m pip install -q "$pkg" 2>&1 | tail -2 || { echo "FAILED to install $pkg"; break; }
done
"$VPY" -c "import espnet2; print('espnet2 ok')" 2>&1 | tail -2
