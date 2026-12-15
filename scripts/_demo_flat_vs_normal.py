#!/usr/bin/env python3
"""Pre-validate the user's planned A/B: judged a real recording, and a flattened copy.

Takes a JVS speaker's own wav, produces a "no downstep" version by replacing its F0 with
a constant pitch via WORLD resynthesis (timbre/formants untouched, so it is still the same
voice and still alignable), then runs the real `sentence_standard.py --wav` path on both.

This is exactly the experiment the user is about to record by hand, so the numbers here
are the expected pattern: normal -> high r, flat -> low r.
"""
import os
import subprocess
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

UTT = "VOICEACTRESS100_006"     # short (27 morae), one clear downstep after mora 8
SPK = "jvs098"
SAMPLES = os.path.join(AC, "samples")
os.makedirs(SAMPLES, exist_ok=True)

src = os.path.join(jp.JVS, SPK, "parallel100", "wav24kHz16bit", f"{UTT}.wav")
assert os.path.exists(src), src

import numpy as np
import pyworld as pw
import soundfile as sf

y, sr = sf.read(src, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)

f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=600, frame_period=5.0)
sp = pw.cheaptrick(y, f0, t, sr)
ap = pw.d4c(y, f0, t, sr)

voiced = f0 > 0
med = float(np.median(f0[voiced]))
# constant pitch: no downstep at all, the learner's dominant error mode
flat = np.where(voiced, med, 0.0)
y_flat = pw.synthesize(flat, sp, ap, sr, frame_period=5.0)

out_flat = os.path.join(SAMPLES, f"{UTT}_FLATTENED_demo.wav")
out_norm = os.path.join(SAMPLES, f"{UTT}_{SPK}_normal.wav")
sf.write(out_flat, y_flat.astype("float32"), sr)
sf.write(out_norm, y.astype("float32"), sr)
print(f"wrote {out_norm}")
print(f"wrote {out_flat}   (constant F0 = {med:.1f} Hz, no downstep)")

for label, w in (("NORMAL", out_norm), ("FLATTENED", out_flat)):
    print("\n" + "=" * 78)
    print(f"### {label}: {os.path.basename(w)}")
    r = subprocess.run(["/root/ac-env/bin/python", "scripts/sentence_standard.py",
                        "check", "--utt", UTT, "--wav", w],
                       cwd=AC, capture_output=True, text=True)
    for ln in (r.stdout or "").splitlines():
        if "Warning" in ln or "pkg_resources" in ln or "warnings.warn" in ln:
            continue
        print(ln)
    if r.returncode != 0:
        print(f"  (exit {r.returncode})")
