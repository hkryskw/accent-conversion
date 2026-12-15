#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

/root/ac-env/bin/python -m py_compile scripts/psola.py scripts/sentence_repair.py \
  && echo COMPILE_OK

echo "=== 恒等测试（refine 后应仍接近 1.0）==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import os, sys
import numpy as np, pyworld as pw, soundfile as sf
sys.path.insert(0, "scripts")
from psola import f0_per_sample, psola
WAV = "samples/VOICEACTRESS100_003_standard_take3.wav"
y, sr = sf.read(WAV, dtype="float64")
if y.ndim > 1: y = y.mean(axis=1)
f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
f0_sp = f0_per_sample(f0, 0.005, len(y), sr)
for ref in (False, True):
    y2 = psola(y, sr, f0_sp, f0_sp, refine=ref)
    ref_rms = float(np.sqrt((y**2).mean()) + 1e-12)
    err = float(np.sqrt(((y - y2)**2).mean()))
    c = float(np.corrcoef(y, y2)[0, 1])
    print(f"  refine={ref}: corr {c:.5f}  SNR {20*np.log10(ref_rms/(err+1e-12)):.1f} dB")
PY

echo
echo "=== 生成 refined 版修复音频 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import os, sys
import numpy as np, soundfile as sf
sys.path.insert(0, "scripts")
# reuse sentence_repair's contour field but with refine=True
import sentence_repair as SR
import psola as PS
orig = SR.psola if hasattr(SR, "psola") else None
# simplest: reproduce repair() with engine=psola, refine default True
info = SR.repair("samples/VOICEACTRESS100_003_standard_take3.wav",
                 "VOICEACTRESS100_003",
                 "samples/AB_engine/5_psola_refined.wav",
                 engine="psola", mode="offset", max_st=6.0)
print("  r:", round(info["r_before"], 3), "->", round(info["r_after"], 3))
PY

echo
echo "=== A/B 目录 ==="
ls -la samples/AB_engine/
