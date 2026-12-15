#!/usr/bin/env python3
"""Test the level hypothesis: synthesise s10 with the TRUE utterance mean (-4.79) instead
of the global constant (-2.34). If the audio becomes clean, the bug is the mel
normalisation scheme, not the model.
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2 import FastSpeech2  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import load_normalised  # noqa: E402
import json  # noqa: E402
import torchaudio  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
AUD = os.path.join(AC, "baseline_outputs", "level_test")
os.makedirs(AUD, exist_ok=True)
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)


def mel22(path):
    y, sr = load_normalised(path, SR)
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    return m.transpose(0, 1)


real = mel22(os.path.join(D16, "s10.wav"))
true_mean = float(real.mean())
print(f"s10 real mel mean = {true_mean:.2f}  (the global constant used was -2.34)")

ck = torch.load(os.path.join(AC, "checkpoints", "fs2_user.pt"), map_location="cpu")
phone_vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
uid = spk2id["user"]
dev = "cuda"
model = FastSpeech2(len(phone_vocab) + 1, len(spk2id))
own = {k: v for k, v in ck["model"].items() if not k.startswith("spk.")}
model.load_state_dict(own, strict=False)
with torch.no_grad():
    model.spk.weight[:] = ck["model"]["spk.weight"]
model = model.to(dev).eval()

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.bigvgan import bigvgan  # noqa: E402
voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                      use_cuda_kernel=False)
voc.remove_weight_norm()
voc = voc.eval().to(dev)

text = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))["s10.wav"]
skel = json.load(open(os.path.join(AC, "dataset", "performance_skeleton.json"),
                      encoding="utf-8"))["s10.wav"]["phones"]
phones = [phone_vocab[p["phone"]] for p in phones_from_text(text)]
dur = [float(x["dur_ms"]) for x in skel][: len(phones)]
if len(dur) != len(phones):
    dur = [80.0] * len(phones)

with torch.no_grad():
    out = model(torch.tensor([phones], device=dev), torch.tensor([uid], device=dev),
                dur_ms=torch.tensor([dur], device=dev, dtype=torch.float32))[0]

for offset, tag in ((-2.34, "global"), (true_mean, "true_utt_mean")):
    mel = out + offset
    with torch.no_grad():
        w = voc(mel.transpose(1, 2).to(dev)).squeeze().detach().cpu().numpy()
    peak = float(np.abs(w).max())
    if peak > 0.9:
        w = w / peak * 0.7
    r = float(np.sqrt((w ** 2).mean()) + 1e-12)
    w = w * (0.05 / r)
    pk = float(np.abs(w).max())
    if pk > 0.9:
        w = w / pk * 0.9
    crest = 20 * np.log10(float(np.abs(w).max()) / (float(np.sqrt((w ** 2).mean())) + 1e-12))
    sf.write(os.path.join(AUD, f"s10_{tag}.wav"), w, SR)
    print(f"  {tag:14} offset={offset:6.2f}  crest={crest:5.1f} dB  "
          f"mel[min,max]=[{float(mel.min()):.1f},{float(mel.max()):.1f}]")

print("\nreal-mel reference: crest was 14.5 dB")
