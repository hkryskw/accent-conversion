#!/usr/bin/env python3
"""Re-evaluate the native-standard demo with two independent F0 trackers.

s10's mora15 (で) shows parselmouth reporting 400+ Hz harmonics; harvest says no pitch.
Compute per-mora contour with (A) parselmouth (as repair's r metric does) and
(B) pyworld harvest, then compare both against held-out native references.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402

TEXT = "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。"
KEY = "VOICEACTRESS100_010"
LEARNER = os.path.join(AC, "my_shadowing_16k/s10.wav")
OUTDIR = os.path.join(AC, "samples/native_ref_demo")

prep = jp.prepare_learner_audio(LEARNER)
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])


def harvest_mora(path):
    q = jp.prepare_learner_audio(path)
    y, sr = ESP._load_wav(q)
    f0, t = ESP._f0_track(y, sr)
    return ESP._mora_st_from_frames(f0, t, groups)


def native_st(spk):
    base = f"/mnt/d/自研模型/jvs_ver1/jvs_ver1/{spk}/parallel100"
    g = jp.group_morae(jp.read_mon(os.path.join(base, "lab", "mon", f"{KEY}.lab")))
    return jp.mora_f0_st(os.path.join(base, "wav24kHz16bit", f"{KEY}.wav"), g)


tmpl = np.load(os.path.join(AC, "dataset/jvs_sentence_std_100.npz"), allow_pickle=True)[KEY]
ref58 = native_st("jvs058")


def cent(x):
    x = np.asarray(x, float)
    return x - np.nanmedian(x)


def r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 else np.nan


files = [("raw", LEARNER),
         ("to_native_jvs001", os.path.join(OUTDIR, "s10_to_native_jvs001.wav")),
         ("to_template98", os.path.join(OUTDIR, "s10_to_template98.wav")),
         ("to_bigru", os.path.join(OUTDIR, "s10_to_bigru.wav"))]

print(f"  {'version':18} {'tracker':10} {'vs jvs058':>10} {'vs tmpl98':>10}  "
      f"{'mora15 parselm':>13}")
for name, path in files:
    q = jp.prepare_learner_audio(path)
    st_pm = jp.mora_f0_st(q, groups)
    st_h = harvest_mora(path)
    print(f"  {name:18} {'parselm':10} {r(cent(st_pm), cent(ref58)):+10.3f} "
          f"{r(cent(st_pm), cent(tmpl)):+10.3f} {st_pm[15]:13.1f}")
    print(f"  {'':18} {'harvest':10} {r(cent(st_h), cent(ref58)):+10.3f} "
          f"{r(cent(st_h), cent(tmpl)):+10.3f} {st_h[15]:13.1f}")
