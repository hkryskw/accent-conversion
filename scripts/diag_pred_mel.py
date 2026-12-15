#!/usr/bin/env python3
"""Compare the model's predicted mel with the real mel on a held-out utterance.

This shows whether the output is degenerate (nearly constant), blurred (too smooth) or
shifted (wrong level) -- the three ways synthesis turns into a hum.
"""
import json
import os
import sys

import numpy as np
import torch
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2 import FRAME_MS  # noqa: E402
from train_fs2_v2 import FastSpeech2V2  # noqa: E402

CK = os.path.join(AC, "checkpoints", "fs2v2_jvs.pt")
MEL = os.path.join(AC, "dataset", "mel22")

ck = torch.load(CK, map_location="cpu")
vocab = ck["phone_vocab"]
spk2id = ck["spk2id"]
inv = {v: k for k, v in vocab.items()}

rows = [json.loads(l) for l in open(os.path.join(AC, "dataset", "ctc", "manifest.jsonl"),
                                    encoding="utf-8")]

model = FastSpeech2V2(len(vocab) + 1, len(spk2id))
model.load_state_dict(ck["model"])
model.eval()

print(f"{'utt':34} {'target mean':>11} {'pred mean':>9} {'target std':>10} {'pred std':>8} "
      f"{'L1':>6}")
with torch.no_grad():
    for r in rows[:5]:
        m = np.load(os.path.join(MEL, r["utt_id"].replace("/", "_") + ".npy")).astype("float32")
        m = m - m.mean()
        tgt = torch.from_numpy(m).transpose(0, 1).unsqueeze(0)
        ph = torch.tensor([[vocab[p] for p in r["phones"]]])
        spk = torch.tensor([spk2id[r["utt_id"].split("_")[0]]])
        dur = torch.zeros_like(ph, dtype=torch.float32)
        # reconstruct durations from the label file timing at frame resolution
        lab = os.path.join("/mnt/d/自研模型/jvs_ver1/jvs_ver1",
                           r["utt_id"].split("_")[0],
                           r["utt_id"].split("_")[1],
                           "lab", "mon", "_".join(r["utt_id"].split("_")[2:]) + ".lab")
        times = []
        for line in open(lab, encoding="utf-8"):
            a = line.split()
            if len(a) >= 3:
                times.append((float(a[1]) - float(a[0])) * 1000)
        dur = torch.tensor([times[: ph.shape[1]]], dtype=torch.float32)
        out = model(ph, spk, dur_ms=dur, mel_len=tgt.shape[1])["mel"]
        t = min(out.shape[1], tgt.shape[1])
        l1 = float((out[0, :t] - tgt[0, :t]).abs().mean())
        print(f"{r['utt_id']:34} {float(tgt.mean()):11.2f} {float(out.mean()):9.2f} "
              f"{float(tgt.std()):10.2f} {float(out.std()):8.2f} {l1:6.2f}")

# how much does the prediction vary across time? (a collapsed model is nearly constant)
print("\nper-frame variation (std over time, averaged over bands):")
with torch.no_grad():
    r = rows[0]
    m = np.load(os.path.join(MEL, r["utt_id"].replace("/", "_") + ".npy")).astype("float32")
    m = m - m.mean()
    print(f"  target: {float(torch.from_numpy(m).std(dim=1).mean()):.3f}")
