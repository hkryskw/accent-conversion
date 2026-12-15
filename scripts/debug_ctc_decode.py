#!/usr/bin/env python3
"""Debug: greedy-decode the CTC model on one JVS utterance and compare with the label."""
import json
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_model.pt")

SPK, UTT = "jvs001", "VOICEACTRESS100_001"
WAV = os.path.join(ROOT, SPK, "parallel100", "wav24kHz16bit", UTT + ".wav")
LAB = os.path.join(ROOT, SPK, "parallel100", "lab", "mon", UTT + ".lab")
TXT = os.path.join(ROOT, SPK, "parallel100", "transcripts_utf8.txt")

text = None
for line in open(TXT, encoding="utf-8"):
    if line.startswith(UTT + ":"):
        text = line.split(":", 1)[1].strip()
gt = [l.split()[2] for l in open(LAB, encoding="utf-8") if len(l.split()) >= 3]
pjt = [p["phone"] for p in phones_from_text(text)]

model, vocab = load_model(CKPT)
inv = {v: k for k, v in vocab.items()}
x = mel_of(WAV).unsqueeze(0)
with torch.no_grad():
    logits = model(x)
print("mel frames", x.shape[1], "-> logits frames", logits.shape[1])
probs = torch.softmax(logits, dim=-1)[0]
conf, idx = probs.max(dim=-1)

# greedy CTC collapse
out, prev = [], -1
for i in range(idx.shape[0]):
    k = int(idx[i])
    if k != prev and k != 0:
        out.append(inv[k])
    prev = k

print(f"\nGT   phones ({len(gt)}): {' '.join(gt[:30])} ...")
print(f"pyopenjtalk ({len(pjt)}): {' '.join(pjt[:30])} ...")
print(f"greedy      ({len(out)}): {' '.join(out[:30])} ...")
print(f"\nblank ratio {(idx == 0).float().mean():.2f}  mean confidence {conf.mean():.2f}")
print("GT == pjt:", gt == pjt)
print("greedy == pjt:", out == pjt)

# ---- forced alignment check
import torchaudio
lp = torch.log_softmax(logits, dim=-1)[0].cpu()
targets = torch.tensor([vocab[p] for p in pjt], dtype=torch.long)
aligned, scores = torchaudio.functional.forced_align(lp.unsqueeze(0),
                                                     targets.unsqueeze(0), blank=0)
a = aligned[0].cpu().numpy()
print(f"\nalignment: len={a.shape[0]} min={a.min()} max={a.max()} "
      f"n_targets={len(pjt)} score={float(scores.mean()):.1f}")

frame_dur = 0.04
gt_spans = []
for l in open(LAB, encoding="utf-8"):
    s = l.split()
    if len(s) >= 3:
        gt_spans.append((s[2], float(s[0]), float(s[1])))

print(f"\n{'i':>3} {'gt_phone':8} {'gt_span':>16} {'pred_phone':8} {'pred_span':>16}")
for t_i in range(min(12, len(pjt))):
    frames = np.where(a == t_i)[0]
    if frames.size:
        ps, pe = frames[0] * frame_dur, (frames[-1] + 1) * frame_dur
        pred = f"{ps:.2f}-{pe:.2f}"
    else:
        pred = "MISSING"
    g = gt_spans[t_i] if t_i < len(gt_spans) else ("?", 0, 0)
    print(f"{t_i:>3} {g[0]:8} {g[1]:7.2f}-{g[2]:<7.2f} {pjt[t_i]:8} {pred:>16}")

