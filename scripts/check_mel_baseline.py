#!/usr/bin/env python3
"""How much is the acoustic model actually learning?

Compare val L1 against the trivial constant predictor (predict zero after mean removal).
If the model is barely below that baseline, the problem is the training recipe, not the
architecture.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

AC = "/mnt/d/自研模型/accent-conversion"
MEL = os.path.join(AC, "dataset", "mel22")

rows = [json.loads(l) for l in open(os.path.join(AC, "dataset", "ctc", "manifest.jsonl"),
                                    encoding="utf-8")]
rng = np.random.default_rng(0)
idx = rng.choice(len(rows), 200, replace=False)

abs_vals = []
for i in idx:
    p = os.path.join(MEL, rows[i]["utt_id"].replace("/", "_") + ".npy")
    m = np.load(p).astype("float32")
    m = m - m.mean()
    abs_vals.append(np.abs(m).ravel())
    if len(abs_vals) >= 200:
        break
a = np.concatenate(abs_vals)
print(f"normalised mel: mean|m| = {a.mean():.3f}  std = {m.std():.3f}")
print(f"  -> predicting zero gives L1 = {a.mean():.3f}")
print(f"  model val_mel = 0.795  =>  improvement "
      f"{(1 - 0.795/a.mean())*100:.1f}%")

# per-frequency structure: how much energy is predictable from the average spectrum?
print(f"  p50={np.percentile(a,50):.3f} p90={np.percentile(a,90):.3f} "
      f"p99={np.percentile(a,99):.3f}")
