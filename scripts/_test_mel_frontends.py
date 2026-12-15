#!/usr/bin/env python3
"""Which mel frontend does BigVGAN actually expect?

Compute the mel two ways on the same JVS wav (torchaudio as mel22_of does, and the
seed-vc/BigVGAN meldataset function), vocode both, and compare output F0 to the source.
"""
import inspect
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.bigvgan import bigvgan, meldataset  # noqa: E402

WAV = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav"
y, sr = sf.read(WAV, dtype="float32")
if y.ndim > 1:
    y = y.mean(axis=1)
import librosa
y22 = librosa.resample(y.astype("float64"), orig_sr=sr, target_sr=22050).astype("float32")

print("mel_spectrogram signature:", inspect.signature(meldataset.mel_spectrogram))

# (a) torchaudio frontend (our mel22_of)
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=22050, n_fft=1024, win_length=1024, hop_length=256, n_mels=80,
    f_min=0, f_max=None, power=1.0, center=False)
a = torch.log(mel_tf(torch.from_numpy(y22).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
a = a.transpose(0, 1).contiguous()                     # (T, 80)
print("torchaudio mel:", tuple(a.shape), "mel_scale default:",
      torchaudio.transforms.MelSpectrogram.__init__.__defaults__ if False else "")

# (b) BigVGAN's own frontend
b = meldataset.mel_spectrogram(torch.from_numpy(y22).unsqueeze(0), n_fft=1024,
                               num_mels=80, sampling_rate=22050,
                               hop_size=256, win_size=1024, fmin=0, fmax=None,
                               center=False)
print("bigvgan mel:", tuple(b.shape))                  # (1, 80, T)
b = b.squeeze(0).transpose(0, 1).contiguous()

voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                      use_cuda_kernel=False)
voc.remove_weight_norm()
dev = "cuda" if torch.cuda.is_available() else "cpu"
voc = voc.eval().to(dev)


def f0med(x, sr_):
    import pyworld as pw
    f0, _ = pw.harvest(x.astype("float64"), sr_, f0_floor=65, f0_ceil=500,
                       frame_period=5.0)
    v = f0[f0 > 0]
    return float(np.median(v)) if v.size else float("nan")


print(f"\nsource f0 median: {f0med(y22, 22050):.1f} Hz (22.05k resample)")
for tag, mel in (("torchaudio", a), ("bigvgan-own", b)):
    with torch.no_grad():
        wav = voc(mel.transpose(0, 1).unsqueeze(0).to(dev)).squeeze().cpu().numpy()
    n = min(len(wav), len(y22))
    print(f"  {tag:12} out {len(wav)} samples  f0 median {f0med(wav[:n], 22050):.1f} Hz")
