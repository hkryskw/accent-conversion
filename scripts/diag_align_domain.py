#!/usr/bin/env python3
"""Why does the CTC aligner collapse on the learner's audio but work on JVS?

Compare per-frame model confidence and mel statistics between a JVS file and a learner file.
"""
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
import json  # noqa: E402

CK = os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt")
JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav"
USR = os.path.join(AC, "my_shadowing_16k", "s01.wav")
TXT_J = AC + "/../../jvs_ver1/jvs_ver1/jvs001/parallel100/transcripts_utf8.txt"

texts = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                       encoding="utf-8"))
t_j = None
for line in open("/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/transcripts_utf8.txt",
                 encoding="utf-8"):
    if line.startswith("VOICEACTRESS100_001:"):
        t_j = line.split(":", 1)[1].strip()

model, vocab, down = load_model(CK)
print(f"down={down}")


def stats(name, wav, text):
    m = mel_of(wav)
    x = m.unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    p = torch.softmax(logits, dim=-1)[0]
    conf, idx = p.max(dim=-1)
    blank = (idx == 0).float().mean().item()
    phones = [q["phone"] for q in phones_from_text(text)]
    print(f"\n{name}: frames={m.shape[0]} logits={logits.shape[1]} phones={len(phones)}")
    print(f"  mel mean={m.mean():.2f} std={m.std():.2f} "
          f"p1={m.quantile(0.01):.2f} p99={m.quantile(0.99):.2f}")
    print(f"  per-frame max prob: mean={conf.mean():.3f} p10={conf.quantile(0.1):.3f}")
    print(f"  blank ratio={blank:.2f}")
    # crude: does greedy decode have the right ratio of phones?
    out, prev = 0, -1
    for i in range(idx.shape[0]):
        k = int(idx[i])
        if k != prev and k != 0:
            out += 1
        prev = k
    print(f"  greedy decoded phones={out} vs target {len(phones)}")


stats("JVS", JVS, t_j)
stats("USER s01", os.path.join(AC, "my_shadowing_16k", "s01.wav"), texts["s01.wav"])
