#!/usr/bin/env python3
"""Is take1's 0.247 real damage, or an artefact of re-aligning a spliced signal?

r_after is measured by RE-ALIGNING the output. Splicing WORLD output into original audio
changes the local waveform, so the aligner may move boundaries and the per-mora contour can
be read from the wrong places. Compare against the ORIGINAL alignment boundaries (the
duration is unchanged, so those boundaries still apply) and look for level dips at the
splice points, which would indicate partial cancellation from blending two versions.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

TEXT = "すみません こんにちは"
BEFORE = os.path.join(AC, "samples", "colleague", "test-test.wav")
AFTER = os.path.join(AC, "samples", "colleague_final", "take1_fixed.wav")
OLD = os.path.join(AC, "samples", "colleague", "test-test_fixed.wav")   # full-WORLD version
pred = predict_sentence_contour(TEXT)

prep = jp.prepare_learner_audio(BEFORE)
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])


def r_of(v):
    n = min(len(v), len(pred))
    ok = np.isfinite(v[:n])
    if ok.sum() < 3:
        return float("nan")
    x = np.asarray(v[:n])[ok]
    y = pred[:n][ok]
    return float(np.corrcoef(x - x.mean(), y - y.mean())[0, 1])


print(f"  {'version':12} {'r same-bound':>13} {'r re-aligned':>13}")
for tag, p in (("before", BEFORE), ("full WORLD", OLD), ("partial", AFTER)):
    prep2 = jp.prepare_learner_audio(p)
    same = jp.mora_f0_st(prep2, groups)
    sp2, _ = SR.align(prep2, TEXT, SR.CKPT)
    g2 = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in sp2
                         if s["start"] is not None])
    re = jp.mora_f0_st(prep2, g2)
    print(f"  {tag:12} {r_of(same):+13.3f} {r_of(re):+13.3f}")

print("\n  per-mora comparison (same boundaries):")
b = jp.mora_f0_st(jp.prepare_learner_audio(BEFORE), groups)
a = jp.mora_f0_st(jp.prepare_learner_audio(AFTER), groups)
print("  mora   before   after     pred")
for i in range(min(len(b), len(a), len(pred))):
    bv = f"{b[i]:+7.2f}" if np.isfinite(b[i]) else "    nan"
    av = f"{a[i]:+7.2f}" if np.isfinite(a[i]) else "    nan"
    print(f"  {i+1:4d} {bv} {av} {pred[i]:+7.2f}")

# level dips: compare short-term envelope of partial vs before
y1, sr = sf.read(BEFORE, dtype="float64")
y2, _ = sf.read(AFTER, dtype="float64")
if y1.ndim > 1:
    y1 = y1.mean(axis=1)
if y2.ndim > 1:
    y2 = y2.mean(axis=1)
n = min(len(y1), len(y2))
hop = int(sr * 0.002)
m = n // hop
e1 = np.sqrt((y1[:m*hop].reshape(m, hop) ** 2).mean(axis=1)) + 1e-12
e2 = np.sqrt((y2[:m*hop].reshape(m, hop) ** 2).mean(axis=1)) + 1e-12
ratio_db = 20 * np.log10(e2 / e1)
print(f"\n  short-term level ratio (after/before): median {np.median(ratio_db):+.1f} dB  "
      f"min {ratio_db.min():+.1f} dB  p5 {np.percentile(ratio_db,5):+.1f} dB")
print(f"  frames below -12 dB: {int(np.sum(ratio_db < -12))} / {m}")
