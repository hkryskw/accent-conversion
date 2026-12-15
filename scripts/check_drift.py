#!/usr/bin/env python3
"""Quantify the rounding drift that the cumulative fix removes."""
import json
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2 import FRAME_MS  # noqa: E402
from train_fs2_v2 import frames_from_dur  # noqa: E402

MEL = os.path.join(AC, "dataset", "mel22")
rows = [json.loads(l) for l in open(os.path.join(AC, "dataset", "ctc", "manifest.jsonl"),
                                    encoding="utf-8")]

old_err, new_err = [], []
for r in rows[:40]:
    spk = r["utt_id"].split("_")[0]
    subset = r["utt_id"].split("_")[1]
    utt = "_".join(r["utt_id"].split("_")[2:])
    lab = os.path.join("/mnt/d/自研模型/jvs_ver1/jvs_ver1", spk, subset, "lab", "mon",
                       utt + ".lab")
    d = []
    for line in open(lab, encoding="utf-8"):
        a = line.split()
        if len(a) >= 3:
            d.append((float(a[1]) - float(a[0])) * 1000)
    d = torch.tensor([d[: len(r["phones"])]], dtype=torch.float32)
    mel_len = np.load(os.path.join(MEL, r["utt_id"].replace("/", "_") + ".npy")).shape[1]

    old_total = int(torch.round(d / FRAME_MS).sum())
    new = frames_from_dur(d, mel_len)
    new_total = int(new.sum())
    old_err.append(abs(old_total - mel_len))
    new_err.append(abs(new_total - mel_len))

print(f"old per-phoneme rounding: mean |total - mel_len| = {np.mean(old_err):.1f} frames "
      f"= {np.mean(old_err)*FRAME_MS:.0f} ms  (max {max(old_err)} frames = {max(old_err)*FRAME_MS:.0f} ms)")
print(f"new cumulative rounding : mean |total - mel_len| = {np.mean(new_err):.1f} frames "
      f"= {np.mean(new_err)*FRAME_MS:.0f} ms  (max {max(new_err)} frames)")
