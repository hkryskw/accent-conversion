#!/usr/bin/env python3
"""Per-mora audit of take1: learner, target, intended field, predicted result, measured result.

r_after dropped 0.576 -> 0.351 even though the correction should move the contour toward the
target by construction. Either the field is wrong somewhere, or the measurement of the output
is reading the wrong things (e.g. the devoiced mora). Print everything side by side.
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

TEXT = "すみません こんにちは"
BEFORE = os.path.join(AC, "samples", "colleague", "test-test.wav")
AFTER = os.path.join(AC, "samples", "colleague_final", "take1_fixed.wav")

pred = predict_sentence_contour(TEXT)
prep = jp.prepare_learner_audio(BEFORE)
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
learner = jp.mora_f0_st(prep, groups)
centres = SR.mora_centres(prep, groups)

rel_l = learner - np.nanmedian(learner)
tmpl = pred - np.nanmedian(pred)
corr = np.where(np.isfinite(tmpl - rel_l), tmpl - rel_l, 0.0)
corr = np.clip(corr, -6.0, 6.0)

print("  mora  learner   target   intended    expected   measured")
prep2 = jp.prepare_learner_audio(AFTER)
measured = jp.mora_f0_st(prep2, groups)
for i in range(min(len(learner), len(pred))):
    lv = f"{learner[i]:+7.2f}" if np.isfinite(learner[i]) else "    nan"
    exp = f"{rel_l[i] + corr[i]:+7.2f}" if np.isfinite(rel_l[i]) else "    nan"
    me = f"{measured[i]:+7.2f}" if np.isfinite(measured[i]) else "    nan"
    print(f"  {i+1:4d} {lv} {tmpl[i]:+7.2f} {corr[i]:+9.2f} {exp:>10} {me:>10}")

def r_of(v, t):
    n = min(len(v), len(t))
    ok = np.isfinite(v[:n])
    if ok.sum() < 3:
        return float("nan")
    x = np.asarray(v[:n])[ok]
    y = t[:n][ok]
    return float(np.corrcoef(x - x.mean(), y - y.mean())[0, 1])

print(f"\n  r(learner, target)  = {r_of(learner, pred):+.3f}")
print(f"  r(measured, target) = {r_of(measured, pred):+.3f}")
print(f"  r(expected, target) = {r_of(rel_l + corr, pred):+.3f}   "
      f"<- what the field intended")

# does the field actually reach the mora centres?
y, sr = sf.read(prep, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
y2, _ = sf.read(BEFORE, dtype="float64")
if y2.ndim > 1:
    y2 = y2.mean(axis=1)
f0, t = pw.harvest(y2, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
voiced = f0 > 0
field = SR.build_offset_field(len(f0), 0.005, centres, tmpl, rel_l, max_st=6.0)
if voiced.any():
    field = field - float(np.median(field[voiced]))
print("\n  field value at each mora centre:")
vals = []
for (c, _e) in centres:
    k = int(np.argmin(np.abs(t - c)))
    vals.append(field[k])
print("  " + " ".join(f"{v:+6.2f}" for v in vals))
print("  intended: " + " ".join(f"{v:+6.2f}" for v in corr))
print(f"\n  r(field@centres, intended corr) = "
      f"{np.corrcoef(np.array(vals), corr)[0,1]:+.3f}")
