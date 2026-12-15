#!/usr/bin/env python3
"""Look for TWO concurrent harmonic series in the learner's take.

"sounds like two people talking" can be a processing artefact, but it can also be literal:
if the take was recorded while a reference played through headphones, the file contains the
learner plus bleed. At original speed the two are roughly synchronous (and mask each other);
compress by 1.4x and the timing relationship changes, exposing both.

A single voice gives ONE harmonic series at f0. Two voices give two interleaved series,
visible as parallel tracks in a narrow-band spectrogram.
"""
import os
import sys

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import librosa  # noqa: E402
import librosa.display  # noqa: E402

AC = "/mnt/d/自研模型/accent-conversion"
OUT = os.path.join(AC, "samples", "AB_artifact")
os.makedirs(OUT, exist_ok=True)

CASES = [("original", os.path.join(AC, "samples",
                                   "VOICEACTRESS100_003_standard_take3.wav")),
         ("A_tempo_only", os.path.join(OUT, "A_tempo_only.wav"))]

for tag, path in CASES:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # narrow band -> harmonics resolve as horizontal tracks
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=4096, hop_length=256)),
                                ref=np.max)
    fig, ax = plt.subplots(figsize=(16, 5))
    img = librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="linear",
                                   hop_length=256, ax=ax, cmap="magma")
    ax.set_ylim(0, 1200)
    ax.set_title(f"{tag}  narrow-band spectrogram (0-1200 Hz)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    p = os.path.join(OUT, f"spec_{tag}.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    print(f"  {p}  ({len(y)/sr:.2f}s)")

# quantitative: how many voiced frames show a strong SECOND harmonic series?
print("\n=== 双音源定量检查 ===")
for tag, path in CASES:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, vflag, vprob = librosa.pyin(y, fmin=70, fmax=400, sr=16000,
                                    frame_length=1024)
    ok = np.isfinite(f0)
    if ok.sum():
        vals = f0[ok]
        hist, edges = np.histogram(vals, bins=40)
        top = np.argsort(hist)[::-1][:5]
        print(f"  {tag}: voiced frames {ok.sum()}  "
              f"F0 p5/p50/p95 = {np.percentile(vals,5):.0f}/"
              f"{np.percentile(vals,50):.0f}/{np.percentile(vals,95):.0f} Hz")
        print(f"    top F0 bins: "
              + ", ".join(f"{(edges[i]+edges[i+1])/2:.0f}Hz x{hist[i]}"
                          for i in top))
        # bimodality: two clusters separated by > 30% would suggest two speakers
        spread = np.percentile(vals, 95) / max(np.percentile(vals, 5), 1.0)
        print(f"    p95/p5 spread = {spread:.2f}  "
              f"({'possibly two sources' if spread > 1.45 else 'consistent with one voice'})")
