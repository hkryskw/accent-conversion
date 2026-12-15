#!/bin/bash
set -u
PY=/root/ac-env/bin/python
echo "=== pin setuptools<81 so pkg_resources exists ==="
$PY -m pip install --no-cache-dir "setuptools<81" 2>&1 | tail -3
echo "=== torch still fine? ==="
$PY -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__, torch.cuda.is_available())"
echo "=== pyworld test (frame-wise f0 replacement) ==="
$PY - <<'EOF'
try:
    import pyworld as pw, numpy as np, soundfile as sf
    print("pyworld", pw.__version__)
    y, sr = sf.read("/mnt/d/自研模型/accent-conversion/baseline_outputs/bridge_v3/conv_s06.wav", dtype="float64")
    if y.ndim > 1: y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=5.0)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    f0_new = np.where(f0 > 0, f0 * 1.15, 0)
    y2 = pw.synthesize(f0_new, sp, ap, sr, frame_period=5.0)
    sf.write("/tmp/pw_test.wav", y2.astype("float32"), sr)
    # verify the shift actually happened
    import parselmouth
    p0 = parselmouth.Sound(y, sampling_frequency=sr).to_pitch(60, 400)
    p1 = parselmouth.Sound(y2, sampling_frequency=sr).to_pitch(60, 400)
    m0 = p0.selected_array["frequency"]; m1 = p1.selected_array["frequency"]
    print("orig median", round(float(np.median(m0[m0>0])),1),
          "-> shifted", round(float(np.median(m1[m1>0])),1),
          "ratio", round(float(np.median(m1[m1>0])/np.median(m0[m0>0])),3))
    print("dur", round(len(y)/sr,3), "->", round(len(y2)/sr,3))
    print("PYWORLD_OK")
except Exception:
    import traceback; traceback.print_exc(); print("PYWORLD_FAIL")
EOF
