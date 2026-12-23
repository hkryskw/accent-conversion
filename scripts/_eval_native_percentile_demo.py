#!/usr/bin/env python3
"""Demonstrate the native-distribution percentile evaluation on learner s10."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402

KEY = "VOICEACTRESS100_010"
TEXT = "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。"
prep = jp.prepare_learner_audio(os.path.join(AC, "my_shadowing_16k/s10.wav"))
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
tmpl = np.load(os.path.join(AC, "dataset/jvs_sentence_std_100.npz"),
               allow_pickle=True)[KEY]
tmpl = tmpl - np.nanmedian(tmpl)


def harvest_mora(path):
    q = jp.prepare_learner_audio(path)
    y, sr = ESP._load_wav(q)
    f0, t = ESP._f0_track(y, sr)
    st = ESP._mora_st_from_frames(f0, t, groups)
    return st - np.nanmedian(st)


def r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 else np.nan


# native distribution: per-speaker contour (already from the same template pipeline)
cache = np.load(os.path.join(AC, "dataset/jvs_contours_all100.npz"), allow_pickle=True)
keys = [k for k in cache.files if k.startswith(KEY + "|")]
native_r = []
for k in keys:
    c = cache[k]
    c = c - np.nanmedian(c)
    native_r.append(r(c, tmpl))
native_r = np.array(native_r)
print(f"native speakers for {KEY}: {len(native_r)}")
print("  r vs native median: mean %.3f  p10 %.3f  min %.3f  max %.3f"
      % (native_r.mean(), np.percentile(native_r, 10), native_r.min(), native_r.max()))

files = [("raw (s10)", os.path.join(AC, "my_shadowing_16k/s10.wav")),
         ("repaired -> template98", os.path.join(AC, "samples/native_ref_demo/s10_to_template98.wav")),
         ("repaired -> BiGRU", os.path.join(AC, "samples/native_ref_demo/s10_to_bigru.wav"))]
for name, p in files:
    rr = r(harvest_mora(p), tmpl)
    pct = (native_r < rr).mean() * 100
    print(f"  {name:24} r {rr:+.3f}   native percentile {pct:5.1f}%")
