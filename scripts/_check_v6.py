#!/usr/bin/env python3
"""Effect of rejecting silence spans: window noise, and r with/without those morae."""
import os
import sys

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
WAV = os.path.join(AC, "samples/long1/long13.wav")
T0, T1 = 3.65, 3.85

def db(x):
    return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)

print(f"  {'version':16} {'window RMS':>11} {'flatness':>10}")
for tag, p in (("original", WAV),
               ("v3", "samples/long1/long13_v3.wav"),
               ("v5", "samples/long1/long13_v5.wav"),
               ("v6", "samples/long1/long13_v6.wav")):
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(T0 * sr):int(T1 * sr)]
    S = np.abs(librosa.stft(seg.astype("float32"), n_fft=1024, hop_length=128))
    print(f"  {tag:16} {db(seg):9.2f} dB {float(np.mean(librosa.feature.spectral_flatness(S=S))):10.5f}")

# r with and without the misaligned quiet morae
full = "".join(PARTS)
prep = jp.prepare_learner_audio(WAV)
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
tgt = np.concatenate([predict_sentence_contour(t) for t in PARTS])
tgt = tgt - np.nanmedian(tgt)

y0, sr = sf.read(WAV, dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
quiet = []
for g in groups:
    a, b = g[0][0], g[-1][1]
    if 20 * np.log10(np.sqrt((y0[int(a*sr):int(b*sr)] ** 2).mean()) + 1e-12) < -60:
        quiet.append((a, b))
print(f"\n  静音/MISALIGNED 拍: {len(quiet)}")

for tag, p in (("v3", "samples/long1/long13_v3.wav"),
               ("v5", "samples/long1/long13_v5.wav"),
               ("v6", "samples/long1/long13_v6.wav")):
    y, _ = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    a2 = jp.mora_f0_st(jp.prepare_learner_audio(os.path.join(AC, p)), groups)
    m = np.isfinite(a2)
    full_r = float(np.corrcoef(a2[m][:len(tgt)][:m.sum()],
                               tgt[:m.sum()])[0, 1])
    keep = m.copy()
    for q in quiet:
        for i, g in enumerate(groups):
            if abs(g[0][0] - q[0]) < 0.02:
                keep[i] = False
    sub_r = float(np.corrcoef(a2[keep][:keep.sum()], tgt[keep])[0, 1])
    print(f"  {tag}: r(全部) {full_r:+.3f}   r(排除 {len(quiet)} 个静音拍) {sub_r:+.3f}")
