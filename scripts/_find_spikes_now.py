#!/usr/bin/env python3
"""Find spike candidates in the BigVGAN output and classify each one.

For every sample that stands far above its local RMS, report:
  - time, amplitude, local RMS;
  - whether the same spike exists in the original (inherited) or only in the output;
  - whether it is inside, outside, or on the edge of the resynthesis mask.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
y0, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
may = SR._span_mask(spans, len(y0), sr, y=y0)
files = {}
for tag, rel in (("original", "samples/long1/long13.wav"),
                 ("world", "samples/long1/long13_v6.wav"),
                 ("bigvgan", "samples/long1/long13_bigvgan.wav")):
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    files[tag] = y[:len(y0)]

# short-window local RMS (20 ms) via convolution
win = int(sr * 0.02)
k = np.ones(win) / win
y = files["bigvgan"]
rms = np.sqrt(np.convolve(y ** 2, k, mode="same") + 1e-20)
ratio = np.abs(y) / rms

# candidate samples: ratio > 6 and local maximum in +-2 ms
cand = np.where(ratio > 6.0)[0]
groups = []
if len(cand):
    s = p = cand[0]
    for c in cand[1:]:
        if c - p > sr // 200:
            groups.append((s, p))
            s = c
        p = c
    groups.append((s, p))
print(f"candidate spike groups (ratio>6): {len(groups)}")
print(f"  {'time':>7} {'peak':>8} {'ratio':>6} {'localRMS':>8} "
      f"{'orig_peak':>9} {'world_peak':>10} {'mask':>7}")
for (s, e) in groups:
    peak = float(np.abs(y[s:e + 1]).max())
    kp = s + int(np.argmax(np.abs(y[s:e + 1])))
    t = kp / sr
    a2, b2 = max(0, kp - sr // 100), min(len(y), kp + sr // 100)
    lt = float(np.sqrt((y[a2:b2] ** 2).mean()) + 1e-12)
    po = float(np.abs(files["original"][a2:b2]).max())
    pw = float(np.abs(files["world"][a2:b2]).max())
    m = may[kp]
    print(f"  {t:7.3f} {peak:8.4f} {peak/lt:6.1f} {lt:8.4f} "
          f"{po:9.4f} {pw:10.4f} {str(bool(m)):>7}")
