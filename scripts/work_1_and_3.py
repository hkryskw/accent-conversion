#!/usr/bin/env python3
"""① nucleus semantics + validation, and ③ mora counting with beam search + phone LM."""
import os
import pickle
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_lexicon import nucleus, labels_info  # noqa: E402
from align_phones import load_model, mel_of  # noqa: E402
from decode_phones import beam_decode  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

VOWELS = set("a i u e o I U".split())
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
LM = os.path.join(AC, "dataset", "ctc", "phone_lm.pkl")

print("=== ① nucleus semantics ===")
print(f"{'word':10} {'mora':>5} {'nucleus':>8} {'internal drop?':>15}  标准")
CASES = [
    ("あたま", "頭高 k=1"), ("さくら", "中高 k=2"), ("ねこ", "平板 k=n"),
    ("くるま", "平板 k=n"), ("こころ", "中高 k=2"), ("たまご", "中高 k=2"),
    ("いもうと", "尾高 k=n(4)"), ("はし", "-"),
]
for w, std in CASES:
    n, k = nucleus(w)
    drop = "yes" if (k and k < n) else "no"
    print(f"{w:10} {n:5d} {k:8d} {drop:>15}  {std}")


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


print("\n=== ③ mora count: greedy vs beam+LM ===")
model, vocab, down = load_model(CTC)
inv = {v: k for k, v in vocab.items()}
lm = pickle.load(open(LM, "rb"))
FILES = [
    ("インターネットってなに1.wav", "インターネットってなに"),
    ("インターネットってなに2.wav", "インターネットってなに"),
    ("インターネットってなに3.wav", "インターネットってなに"),
    ("前に進んでください.wav", "まえにすすんでください"),
    ("後ろに見てください.wav", "うしろにみてください"),
]
print(f"{'file':30} {'text':>5} {'greedy':>7} {'beam':>6}")
for name, text in FILES:
    p = os.path.join("/mnt/d/自研模型/test-audio", name)
    if not os.path.exists(p):
        continue
    m = mel_of(p)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    idx = logits[0].argmax(-1).cpu().numpy()
    g, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            g.append(inv[k])
        prev = k
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    b, _ = beam_decode(lp, vocab, inv, lm, 0.6, 0.4, 16, 5)
    tgt = len(morae([q["phone"] for q in phones_from_text(text)]))
    print(f"{name:30} {tgt:5d} {len(morae(g)):7d} {len(morae(b)):6d}")
