#!/usr/bin/env python3
"""Prototype: WORLD-repaired take -> 22.05k mel -> BigVGAN -> 48k.

Checks whether the neural vocoder preserves the corrected F0 contour before wiring it
into sentence_repair.
"""
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.bigvgan import bigvgan  # noqa: E402
from level_norm import load_normalised  # noqa: E402

SR22, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
SRC = os.path.join(AC, "samples/long1/long13_v6.wav")
OUT = os.path.join(AC, "samples/long1/long13_v6_bigvgan.wav")

print("cuda:", torch.cuda.is_available(), torch.__version__)

# 1) mel, exactly like mel22_of (level normalised to -25 dBFS, torchaudio mel, natural log)
y22, _ = load_normalised(SRC, SR22)
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR22, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)
m = torch.log(mel_tf(torch.from_numpy(y22).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
mel = m.transpose(0, 1).contiguous()
print("mel:", tuple(mel.shape))

# 2) BigVGAN
voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                      use_cuda_kernel=False)
voc.remove_weight_norm()
dev = "cuda" if torch.cuda.is_available() else "cpu"
voc = voc.eval().to(dev)
with torch.no_grad():
    wav = voc(mel.transpose(0, 1).unsqueeze(0).to(dev)).squeeze().cpu().numpy()
print("wav22:", wav.shape, "expected frames*256:", mel.shape[0] * HOP)

# 3) back to 48k and match the source length exactly
y48 = librosa.resample(wav, orig_sr=SR22, target_sr=48000)
y_orig, sr_orig = sf.read(SRC, dtype="float64")
if y_orig.ndim > 1:
    y_orig = y_orig.mean(axis=1)
n = min(len(y48), len(y_orig))
y48 = y48[:n]
if len(y48) < len(y_orig):
    y48 = np.concatenate([y48, np.zeros(len(y_orig) - len(y48))])
# match level
scale = np.sqrt((y_orig ** 2).mean()) / (np.sqrt((y48 ** 2).mean()) + 1e-12)
y48 = y48 * scale
sf.write(OUT, y48.astype("float32"), 48000)
print("wrote", OUT, f"{len(y48)/48000:.3f}s  peak {np.abs(y48).max():.3f}")

# 4) F0 contour check: need the same alignment as the repair
import sentence_repair as SR  # noqa: E402
import jvs_prosody as jp  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
full = "".join(parts)
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
from seq_contour_predictor import predict_sentence_contour  # noqa: E402
tgt = np.concatenate([predict_sentence_contour(t) for t in parts])
tgt = tgt - np.nanmedian(tgt)

def r_of(path, label):
    p = jp.prepare_learner_audio(os.path.join(AC, path))
    v = jp.mora_f0_st(p, groups)
    m2 = np.isfinite(v)
    r = float(np.corrcoef(v[m2][:len(tgt)], tgt[:m2.sum()])[0, 1])
    print(f"  {label:22} r = {r:+.3f}  voiced morae {int(m2.sum())}")
    return r

r_of("samples/long1/long13.wav", "original")
r_of("samples/long1/long13_v6.wav", "WORLD v6")
r_of("samples/long1/long13_v6_bigvgan.wav", "BigVGAN from v6")
