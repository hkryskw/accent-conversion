#!/usr/bin/env python3
"""Fix the level-induced domain shift by offsetting the log-mel to the JVS mean."""
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

JVS_MEAN = -6.78
CK = os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt")
model, vocab, down = load_model(CK)
inv = {v: k for k, v in vocab.items()}


def decode(path, delta=0.0, text=None):
    m = mel_of(path)
    m = m + delta
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    idx = logits[0].argmax(-1).cpu().numpy()
    out, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            out.append(inv[k])
        prev = k
    tgt = [p["phone"] for p in phones_from_text(text)] if text else None
    return out, float(m.mean()), tgt


def show(tag, out, mean, tgt):
    print(f"\n{tag}: mel_mean={mean:.2f} phones={len(out)}")
    print("  " + " ".join(out))
    if tgt:
        print(f"  target({len(tgt)}): " + " ".join(tgt))


WAV = "/mnt/d/自研模型/accent-conversion/test_inbox/out/massugu-test_raw.wav"
TXT = "まっすぐ前に進んでください"
m0 = float(mel_of(WAV).mean())
print(f"learner mel_mean={m0:.2f}  JVS={JVS_MEAN:.2f}  delta={JVS_MEAN-m0:+.2f}")
show("[offset to JVS]", *decode(WAV, JVS_MEAN - m0, TXT))

# also try a couple of nearby offsets
for d in (1.5, 2.0, 3.5):
    show(f"[offset +{d}]", *decode(WAV, d, TXT))
