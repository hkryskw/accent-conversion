#!/usr/bin/env python3
"""Phone error rate of free decoding on the learner's 10 recordings.

If most utterances decode far below the JVS level, the problem is the recording channel
(level/noise), not one bad take.
"""
import json
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
CK = os.environ.get("CTC_CKPT", os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt"))
model, vocab, down = load_model(CK)
inv = {v: k for k, v in vocab.items()}


def edit(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    d[:, 0] = np.arange(len(a) + 1)
    d[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(d[len(a), len(b)])


def greedy(path, delta):
    m = mel_of(path) + delta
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


texts = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))
print(f"{'file':10} {'mel':>6} {'delta':>6} {'n_hyp':>6} {'n_tgt':>6} {'PER':>6}")
for name in sorted(texts):
    wav = os.path.join(D16, name)
    tgt = [p["phone"] for p in phones_from_text(texts[name])]
    m0 = float(mel_of(wav).mean())
    best = None
    for delta in (0.0, -6.78 - m0):
        hyp, mean = greedy(wav, delta)
        per = edit(hyp, tgt) / max(len(tgt), 1)
        if best is None or per < best[2]:
            best = (delta, mean, per, len(hyp))
    print(f"{name:10} {m0:6.2f} {best[0]:+6.2f} {best[3]:6d} {len(tgt):6d} {best[2]:6.3f}")
