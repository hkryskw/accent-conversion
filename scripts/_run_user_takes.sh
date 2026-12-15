#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

echo "############ audio info ############"
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import os
import numpy as np
import soundfile as sf
D = "/mnt/d/自研模型/accent-conversion/samples"
for f in ("VOICEACTRESS100_003_flat.wav", "VOICEACTRESS100_003_standard.wav"):
    p = os.path.join(D, f)
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = float(np.sqrt((y ** 2).mean()))
    print(f"{f:42} sr={sr:6d} dur={len(y)/sr:6.2f}s "
          f"rms={20*np.log10(rms+1e-12):6.1f} dBFS peak={np.abs(y).max():.3f}")
PY

for tag in standard flat; do
  echo
  echo "############ $tag ############"
  /root/ac-env/bin/python scripts/sentence_standard.py check \
      --utt VOICEACTRESS100_003 \
      --wav "samples/VOICEACTRESS100_003_${tag}.wav" 2>&1 \
    | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"
  echo "  [exit=$?]"
done
