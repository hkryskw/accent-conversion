#!/usr/bin/env bash
set -u
echo "=== ffmpeg denoise-related filters ==="
ffmpeg -hide_banner -filters 2>/dev/null | grep -E 'afftdn|anlmdn|highpass|loudnorm|arnndn|deesser|dynaudnorm' || echo "(none matched)"
echo
echo "=== python denoise libs ==="
for m in noisereduce torchaudio librosa soundfile parselmouth pyworld; do
  if /root/ac-env/bin/python -c "import $m" 2>/dev/null; then
    echo "  $m: OK"
  else
    echo "  $m: MISSING"
  fi
done
