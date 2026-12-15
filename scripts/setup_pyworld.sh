#!/bin/bash
set -u
PY=/root/ac-env/bin/python
echo "=== ffmpeg rubberband? ==="
ffmpeg -hide_banner -filters 2>/dev/null | grep -i -E 'rubber|atempo' || echo "no rubberband"
echo "=== install pyworld ==="
$PY -m pip install --no-cache-dir pyworld 2>&1 | tail -8
echo "=== test ==="
$PY - <<'EOF'
try:
    import pyworld as pw
    import numpy as np, soundfile as sf
    print("pyworld", pw.__version__)
    y, sr = sf.read("/mnt/d/自研模型/accent-conversion/baseline_outputs/bridge_v3/conv_s06.wav", dtype="float64")
    if y.ndim > 1: y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=5.0)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    f0_new = np.where(f0 > 0, f0 * 1.2, 0)
    y2 = pw.synthesize(f0_new, sp, ap, sr, frame_period=5.0)
    sf.write("/tmp/pw_test.wav", y2.astype("float32"), sr)
    print("orig dur", len(y)/sr, "resynth dur", len(y2)/sr, "PYWORLD_OK")
except Exception:
    import traceback; traceback.print_exc(); print("PYWORLD_FAIL")
EOF
