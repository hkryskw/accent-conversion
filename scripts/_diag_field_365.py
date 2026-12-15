#!/usr/bin/env python3
"""What is the repair doing at 3.65-3.85 s? Dump the field, the mask weights and check for
partial-cancellation from blending WORLD output back with the original."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

T0, T1 = 3.65, 3.85
before = "samples/long1/long13.wav"
after = "samples/long1/long13_v3.wav"
dump = os.path.join(AC, "samples/long1/_dump365")
os.makedirs(dump, exist_ok=True)

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
SR.repair(before, None, after, engine="world", mode="offset", text_parts=PARTS,
          strength=0.6, max_shift_st=2.5, dump_dir=dump)

d = np.load(os.path.join(dump, "03_f0_analysis.npz"))
f0 = d["f0_hz"]; t = d["t_sec"]; voiced = d["voiced"]
applied = d["offset_field_st"]; raw = d["field_raw_st"]
print("\n  3.65-3.85 s 内:")
m = (t >= T0) & (t <= T1)
print(f"    frames {m.sum()}  voiced {int(voiced[m].sum())}")
for i in np.where(m)[0][:40:2]:
    print(f"    t={t[i]:.3f}  f0 {f0[i]:7.1f}  voiced {int(voiced[i])}  "
          f"raw {raw[i]:+6.2f}  applied {applied[i]:+6.2f}")

# blend weight actually used (same construction as in repair)
prep = jp.prepare_learner_audio(before)
spans, _ = SR.align(prep, "".join(PARTS), SR.CKPT)
y, sr = sf.read(os.path.join(AC, before), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
may = SR._span_mask(spans, len(y), sr)
w = SR._smooth_weight(may, sr, 12.0)
a, b = int(T0 * sr), int(T1 * sr)
print(f"\n  may mask 覆盖率 {may[a:b].mean()*100:.1f}%   "
      f"blend 权重 mean {w[a:b].mean():.3f} min {w[a:b].min():.3f} max {w[a:b].max():.3f}")

# is the output there a blend of two different phases -> cancellation?
y2, _ = sf.read(os.path.join(AC, after), dtype="float64")
if y2.ndim > 1:
    y2 = y2.mean(axis=1)
n = min(len(y), len(y2))
c = float(np.corrcoef(y[a:min(b, n)], y2[a:min(b, n)])[0, 1])
print(f"  corr(original, output) in the window = {c:.3f}")

# spectral comparison
import librosa
for tag, sig in (("before", y), ("after", y2)):
    seg = sig[a:min(b, n)]
    S = np.abs(librosa.stft(seg.astype("float32"), n_fft=1024, hop_length=128))
    print(f"    {tag}: flatness {float(np.mean(librosa.feature.spectral_flatness(S=S))):.5f}")
