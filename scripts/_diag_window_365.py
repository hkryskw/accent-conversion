#!/usr/bin/env python3
"""What is at 3.65-3.85 s in the long take, and what did the repair do there?

Compare the original (v3_before_lm) and the repaired (v3_after_lm) in that window:
level, spectral flatness (graininess), HF share, and the alignment's phone at that time.
Then check whether the window was corrected or copied, and whether F0 was assigned where the
source had no pitch (which would make WORLD turn noise into a buzzy tone).
"""
import os
import sys

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
BEFORE = "samples/long1/long13_v3_before_lm.wav"
AFTER = "samples/long1/long13_v3_after_lm.wav"
T0, T1 = 3.65, 3.85

full = "".join(PARTS)
prep = jp.prepare_learner_audio("samples/long1/long13.wav")
spans, _ = SR.align(prep, full, SR.CKPT)
print("  该时间段内的音素（对齐结果）:")
for s in spans:
    if s["end"] is None:
        continue
    if s["end"] >= T0 and s["start"] <= T1:
        print(f"    {s['phone']:5} {s['start']:.3f}-{s['end']:.3f}")


def db(x):
    return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)


for tag, p in (("before", BEFORE), ("after", AFTER)):
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(T0 * sr):int(T1 * sr)]
    S = np.abs(librosa.stft(seg.astype("float32"), n_fft=1024, hop_length=128))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    tot = (S ** 2).sum() + 1e-30
    hf = float((S[f > 4000] ** 2).sum() / tot)
    lf = float((S[(f > 100) & (f < 300)] ** 2).sum() / tot)
    f0, t = pw.harvest(seg, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
    pos = f0[f0 > 0]
    print(f"\n  {tag}: RMS {db(seg):6.1f} dBFS  peak {np.abs(seg).max():.4f}  "
          f"flatness {flat:.5f}  HF>4k {hf*100:5.1f}%  100-300Hz {lf*100:5.1f}%")
    print(f"    voiced frames {len(pos)}/{len(f0)}" +
          (f"  F0 median {np.median(pos):.0f} Hz" if len(pos) else ""))

# per-frame comparison inside the window
y1, sr = sf.read(os.path.join(AC, BEFORE), dtype="float64")
y2, _ = sf.read(os.path.join(AC, AFTER), dtype="float64")
if y1.ndim > 1:
    y1 = y1.mean(axis=1)
if y2.ndim > 1:
    y2 = y2.mean(axis=1)
a = int(T0 * sr)
hop = int(sr * 0.01)
n = int((T1 - T0) * sr)
print("\n  10 ms 帧电平对比（before / after / 差）:")
for i in range(n // hop):
    s = a + i * hop
    e1 = db(y1[s:s + hop])
    e2 = db(y2[s:s + hop])
    print(f"    {T0 + i*0.01:.2f}s  {e1:7.1f} {e2:7.1f}  {e2-e1:+6.1f} dB")
