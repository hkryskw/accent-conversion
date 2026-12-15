#!/usr/bin/env python3
"""Where does the prediction lose energy: uniformly, or mostly in the high bands?

If the error is concentrated in high frequencies, the output is over-smoothed and a
band-wise correction (spectral tilt) could recover intelligibility without retraining.
"""
import json
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2 import FastSpeech2  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import load_normalised  # noqa: E402
import torchaudio  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)


def mel22(path):
    y, sr = load_normalised(path, SR)
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    return m.transpose(0, 1)


ck = torch.load(os.path.join(AC, "checkpoints", "fs2_user.pt"), map_location="cpu")
vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
model = FastSpeech2(len(vocab) + 1, len(spk2id))
own = {k: v for k, v in ck["model"].items() if not k.startswith("spk.")}
model.load_state_dict(own, strict=False)
with torch.no_grad():
    model.spk.weight[:] = ck["model"]["spk.weight"]
model.eval()

texts = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))
skel = json.load(open(os.path.join(AC, "dataset", "performance_skeleton.json"),
                      encoding="utf-8"))

err_sum = np.zeros(N_MEL)
pred_std = np.zeros(N_MEL)
true_std = np.zeros(N_MEL)
n = 0
with torch.no_grad():
    for name in sorted(texts)[:6]:
        phones = [vocab[p["phone"]] for p in phones_from_text(texts[name])]
        s = skel[name]["phones"]
        dur = [float(x["dur_ms"]) for x in s][: len(phones)]
        if len(dur) != len(phones):
            continue
        tgt = mel22(os.path.join(D16, name))
        tgt_n = tgt - tgt.mean()
        out = model(torch.tensor([phones]), torch.tensor([spk2id["user"]]),
                    dur_ms=torch.tensor([dur], dtype=torch.float32),
                    mel_len=tgt_n.shape[0])[0][0]
        t = min(out.shape[0], tgt_n.shape[0])
        err_sum += (out[:t] - tgt_n[:t]).abs().mean(0).numpy()
        pred_std += out[:t].std(0).numpy()
        true_std += tgt_n[:t].std(0).numpy()
        n += 1

err_sum /= n
pred_std /= n
true_std /= n
print(f"{'band':>5} {'|err|':>7} {'pred std':>9} {'true std':>9} {'ratio':>7}")
for b in range(0, N_MEL, 8):
    print(f"{b:>5} {err_sum[b]:7.2f} {pred_std[b]:9.2f} {true_std[b]:9.2f} "
          f"{pred_std[b]/max(true_std[b],1e-6):7.2f}")
print(f"\nmean |err| low bands (0-19)   = {err_sum[:20].mean():.2f}")
print(f"mean |err| high bands (60-79) = {err_sum[60:].mean():.2f}")
print(f"pred/true std ratio, low  = {pred_std[:20].mean()/max(true_std[:20].mean(),1e-6):.2f}")
print(f"pred/true std ratio, high = {pred_std[60:].mean()/max(true_std[60:].mean(),1e-6):.2f}")
