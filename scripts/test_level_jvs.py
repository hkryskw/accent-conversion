#!/usr/bin/env python3
"""Is the failure caused by level alone? Attenuate a clean JVS file to the learner's
level and decode it with the same model."""
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav"
CK = os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt")
model, vocab, down = load_model(CK)
inv = {v: k for k, v in vocab.items()}


def greedy(path):
    m = mel_of(path)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    idx = logits[0].argmax(-1).cpu().numpy()
    out, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            out.append(inv[k])
        prev = k
    return out, float(m.mean())


y, sr = sf.read(JVS, dtype="float32")
if y.ndim > 1:
    y = y.mean(axis=1)
orig_rms = float(np.sqrt((y ** 2).mean()))
print(f"JVS rms={orig_rms:.5f} ({20*np.log10(orig_rms):.1f} dBFS)")

for target_db in (None, -45.7, -35.0):
    if target_db is None:
        z = y
        tag = "original"
    else:
        g = 10 ** (target_db / 20) / orig_rms
        z = y * g
        tag = f"{target_db} dBFS"
    sf.write("/tmp/jvs_probe.wav", z, sr)
    ph, mmean = greedy("/tmp/jvs_probe.wav")
    print(f"  {tag:12} mel_mean={mmean:6.2f}  phones={len(ph):3}  {' '.join(ph[:24])}")

print("\ntarget length 80; learner recording mel_mean was -9.45")
