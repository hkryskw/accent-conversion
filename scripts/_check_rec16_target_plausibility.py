#!/usr/bin/env python3
"""Is the forced target itself plausible? Compare its mora-to-mora jumps with native data."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

text = open(os.path.join(AC, "samples/rec16/rec16.txt"), encoding="utf-8").read().strip()
parts = [text]
pred = np.concatenate([predict_sentence_contour(t) for t in parts])
pred = pred - np.nanmedian(pred)
scale = 1.61
tgt = pred * scale

def adj_stats(x, label):
    d = np.diff(x[np.isfinite(x)])
    print(f"  {label:28} adjacent |Δ| mean {np.mean(np.abs(d)):5.2f}  "
          f"p90 {np.percentile(np.abs(d),90):5.2f}  max {np.max(np.abs(d)):5.2f}")

adj_stats(pred, "BiGRU prediction (unscaled)")
adj_stats(tgt, "style-scaled target (x1.61)")

# 100 native templates
d = np.load(os.path.join(AC, "dataset/jvs_sentence_std_100.npz"), allow_pickle=True)
alladj = []
for k in d.files:
    c = d[k]
    c = c[np.isfinite(c)]
    if len(c) > 3:
        alladj.append(np.diff(c))
alladj = np.concatenate(alladj)
print(f"  100 native sentence templates: adjacent |Δ| mean {np.mean(np.abs(alladj)):5.2f}  "
      f"p90 {np.percentile(np.abs(alladj),90):5.2f}  max {np.max(np.abs(alladj)):5.2f}")

# jvs089's own 20 utterances, mora-level
base = os.path.join(jp.JVS, "jvs089", "parallel100")
vals = []
for u in sorted(jp.transcripts("parallel100"))[:20]:
    lab = os.path.join(base, "lab", "mon", f"{u}.lab")
    wav = os.path.join(base, "wav24kHz16bit", f"{u}.wav")
    if not (os.path.exists(lab) and os.path.exists(wav)):
        continue
    y, sr = ESP._load_wav(wav)
    groups = jp.group_morae(jp.read_mon(lab))
    f0, t = ESP._f0_track(y, sr)
    ms = ESP._mora_st_from_frames(f0, t, groups)
    ms = ms[np.isfinite(ms)]
    if len(ms) > 3:
        vals.append(np.diff(ms))
vals = np.concatenate(vals)
print(f"  jvs089 own contours:          adjacent |Δ| mean {np.mean(np.abs(vals)):5.2f}  "
      f"p90 {np.percentile(np.abs(vals),90):5.2f}  max {np.max(np.abs(vals)):5.2f}")
print("\n  scaled target per-mora:", np.round(tgt, 1))
