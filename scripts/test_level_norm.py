#!/usr/bin/env python3
"""Does input level explain the phone confusion? Normalise and re-decode."""
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402

WAV = sys.argv[1] if len(sys.argv) > 1 else \
    "/mnt/d/自研模型/accent-conversion/test_inbox/out/massugu-test_raw.wav"
CK = os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt")

y, sr = sf.read(WAV, dtype="float32")
if y.ndim > 1:
    y = y.mean(axis=1)
print(f"raw rms={np.sqrt((y**2).mean()):.5f} peak={np.abs(y).max():.4f}")

model, vocab, down = load_model(CK)
inv = {v: k for k, v in vocab.items()}


def greedy(wav_path):
    m = mel_of(wav_path)
    print(f"  mel mean={m.mean():.2f} p1={m.quantile(0.01):.2f} p99={m.quantile(0.99):.2f}")
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    idx = logits[0].argmax(-1).cpu().numpy()
    out, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            out.append(inv[k])
        prev = k
    return out


print("\n=== original level ===")
print(" ".join(greedy(WAV)))

for target_db in (-20.0, -14.0):
    g = 10 ** (target_db / 20.0) / max(np.sqrt((y ** 2).mean()), 1e-9)
    z = np.clip(y * g, -1, 1)
    out_path = "/tmp/norm.wav"
    sf.write(out_path, z, sr)
    print(f"\n=== normalised to {target_db} dBFS (gain x{g:.1f}) ===")
    print(" ".join(greedy(out_path)))
