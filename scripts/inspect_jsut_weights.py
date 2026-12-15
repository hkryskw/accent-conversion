#!/usr/bin/env python3
"""Inspect the JSUT FastSpeech2 checkpoint: which tensors can transfer into our model?"""
import os
import sys

import torch

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
from train_fs2_joint import FS2  # noqa: E402

CK = ("/mnt/d/自研模型/espnet_models/jsut_fastspeech2/exp/"
      "tts_train_fastspeech2_raw_phn_jaconv_pyopenjtalk/train.loss.ave_5best.pth")
sd = torch.load(CK, map_location="cpu")
if "model" in sd:
    sd = sd["model"]
print(f"JSUT tensors: {len(sd)}")
print("sample keys:")
for k in list(sd)[:15]:
    print(f"  {k}  {tuple(sd[k].shape)}")

# what does our model look like with ESPnet-compatible dims?
for (hid, nhead, ffn) in ((384, 2, 1536), (384, 4, 1024)):
    m = FS2(41, 96, hid=hid, nhead=nhead, ffn=ffn)
    ours = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    shapes = {}
    for k, v in sd.items():
        shapes.setdefault(tuple(v.shape), []).append(k)
    matched = sum(1 for k, s in ours.items() if s in shapes)
    total = len(ours)
    print(f"\nconfig hid={hid} nhead={nhead} ffn={ffn}: params "
          f"{sum(p.numel() for p in m.parameters())/1e6:.1f}M")
    print(f"  our tensors whose SHAPE exists in JSUT: {matched}/{total}")
    # show a few plausible pairs for the best config
    if hid == 384 and ffn == 1536:
        n = 0
        for k, s in ours.items():
            if s in shapes and n < 12:
                print(f"    {k} {s}  <-  {shapes[s][0]}")
                n += 1
