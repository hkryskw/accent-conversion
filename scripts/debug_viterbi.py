#!/usr/bin/env python3
"""Debug the Viterbi path: how many frames does each phone get?"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import json
from align_phones import load_model, mel_of, ctc_viterbi  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

USR = os.path.join(AC, "my_shadowing_16k", "s01.wav")
texts = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                       encoding="utf-8"))
text = texts["s01.wav"]
CK = os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt")

model, vocab, down = load_model(CK)
phones = [p["phone"] for p in phones_from_text(text)]
idx = [vocab[p] for p in phones]
m = mel_of(USR)
import torch
with torch.no_grad():
    logits = model(m.unsqueeze(0))
lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
print("T,C:", lp.shape, "n_phones:", len(phones))

path, score = ctc_viterbi(lp, idx)
print("score:", score)
blank = (path == -1).mean()
print("blank ratio:", round(float(blank), 3))
counts = [(phones[i], int((path == i).sum())) for i in range(len(phones))]
print("first 15 phone frame counts:", counts[:15])
print("total assigned:", sum(c[1] for c in counts), "of", len(path))
