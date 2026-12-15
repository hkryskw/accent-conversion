#!/usr/bin/env python3
"""Mora count from FREE decoding (not from forced alignment).

Forced alignment forces the target phone sequence onto the audio, so it can never report
a mora-count difference. The honest measure is the free (greedy) decode.
"""
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

VOWELS = set("a i u e o I U".split())
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
CASES = [
    ("後ろに見てください.wav", "うしろにみてください"),
    ("後ろにみってください.wav", "うしろにみってください"),
    ("前に進んでください.wav", "まえにすすんでください"),
    ("インターネットってなに1.wav", "インターネットってなに"),
    ("インターネットってなに2.wav", "インターネットってなに"),
]


def morae(ph):
    out, i = [], 0
    while i < len(ph):
        p = ph[i]
        if p in ("sil", "pau"):
            i += 1
            continue
        if p in ("N", "cl") or p in VOWELS:
            out.append(p)
            i += 1
        elif i + 1 < len(ph) and ph[i + 1] in VOWELS:
            out.append(p + ph[i + 1])
            i += 2
        else:
            out.append(p)
            i += 1
    return out


model, vocab, down = load_model(CTC)
inv = {v: k for k, v in vocab.items()}

print(f"{'file':30} {'text-morae':>10} {'heard-morae':>11} {'diff':>5}  first听错")
for name, text in CASES:
    p = os.path.join("/mnt/d/自研模型/test-audio", name)
    if not os.path.exists(p):
        continue
    m = mel_of(p)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    idx = logits[0].argmax(-1).cpu().numpy()
    hyp, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            hyp.append(inv[k])
        prev = k
    mt, mh = len(morae([q["phone"] for q in phones_from_text(text)])), len(morae(hyp))
    print(f"{name:30} {mt:10d} {mh:11d} {mh-mt:+5d}")
