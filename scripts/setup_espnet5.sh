#!/bin/bash
set -u
VENV=/root/espnet-env
VPY="$VENV/bin/python"
SP="$VENV/lib/python3.10/site-packages"

# Minimal shim: ESPnet imports tacotron_cleaner at module load, but we only use the
# Japanese (pyopenjtalk) path, so identity cleaners are enough.
mkdir -p "$SP/tacotron_cleaner"
cat > "$SP/tacotron_cleaner/__init__.py" <<'EOF'
"""Minimal stand-in for the NVIDIA tacotron_cleaner package (English only upstream)."""
EOF
cat > "$SP/tacotron_cleaner/cleaners.py" <<'EOF'
"""Identity cleaners; the Japanese path does not use these."""


def basic_cleaners(text):
    return text


def english_cleaners(text):
    return text


def transliteration_cleaners(text):
    return text


def phoneme_cleaners(text):
    return text
EOF
echo "shim written"

for i in $(seq 1 12); do
  out=$("$VPY" -c "from espnet2.bin.tts_inference import Text2Speech" 2>&1)
  if [ $? -eq 0 ]; then echo "TEXTTOSPEECH OK"; break; fi
  echo "round $i: $(echo "$out" | tail -1)"
  miss=$(echo "$out" | grep -oP "No module named '\K[^'.]+" | head -1)
  [ -z "$miss" ] && { echo "$out" | tail -8; break; }
  case "$miss" in
    yaml) pkg="pyyaml" ;;
    sklearn) pkg="scikit-learn" ;;
    *) pkg="$miss" ;;
  esac
  "$VPY" -m pip install -q "$pkg" 2>&1 | tail -1 || { echo "FAILED $pkg"; break; }
done
