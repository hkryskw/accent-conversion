#!/usr/bin/env python3
"""Time each stage of the model to find the real bottleneck."""
import os
import sys
import time

import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2_v2 import FastSpeech2V2  # noqa: E402

dev = "cuda"
B, T, L = 24, 100, 700
model = FastSpeech2V2(41, 95).to(dev).eval()
ph = torch.randint(1, 40, (B, T), device=dev)
spk = torch.zeros(B, dtype=torch.long, device=dev)
dur = torch.full((B, T), 70.0, device=dev)
mask = torch.zeros(B, T, dtype=torch.bool, device=dev)


def timed(fn, n=5):
    with torch.no_grad():
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            out = fn()
        torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000, out


h = model.encode(ph, spk)
t_enc, _ = timed(lambda: model.encode(ph, spk))
print(f"encode (4 layers, T={T}): {t_enc:7.1f} ms")

frames = torch.full((B, T), 7.0, device=dev)
t_lr, (z, fm) = timed(lambda: model.length_regulate(h, frames, mask))
print(f"length_regulate (loop) : {t_lr:7.1f} ms   z={tuple(z.shape)}")

t_dec, _ = timed(lambda: model.decoder(model.dec_pos(z), src_key_padding_mask=fm))
print(f"decoder (4 layers, L={z.shape[1]}): {t_dec:7.1f} ms")

t_mel, _ = timed(lambda: model.mel_out(model.decoder(model.dec_pos(z), src_key_padding_mask=fm)))
print(f"decoder+linear         : {t_mel:7.1f} ms")

t_post, _ = timed(lambda: model.postnet(model.mel_out(
    model.decoder(model.dec_pos(z), src_key_padding_mask=fm))))
print(f"+ postnet              : {t_post:7.1f} ms")
