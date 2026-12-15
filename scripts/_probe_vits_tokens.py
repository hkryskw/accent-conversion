#!/usr/bin/env python3
"""Probe ESPnet VITS frontend tokens and duration format."""
import glob
import os

import torch

LOCAL = "/mnt/d/自研模型/espnet_models/jvs001_vits"
cfg = glob.glob(os.path.join(LOCAL, "**", "config.yaml"), recursive=True)
ck = glob.glob(os.path.join(LOCAL, "**", "*.pth"), recursive=True)
from espnet2.bin.tts_inference import Text2Speech

tts = Text2Speech(train_config=cfg[0], model_file=ck[0], device="cpu")
TEXT = "見て見て、あのさ、この飼い主は"
out = tts.preprocess_fn("<dummy>", dict(text=TEXT))
print("preprocess keys:", list(out.keys()))
ids = out["text"]
print("ids:", ids)
toks = [tts.token_list[int(i)] for i in ids]
print("tokens:", toks)
print("n tokens:", len(toks))
with torch.no_grad():
    res = tts(TEXT)
print("result keys:", list(res.keys()))
d = res.get("duration")
if d is not None:
    print("duration shape:", tuple(d.shape), "values:", d.tolist())
print("wav shape:", tuple(res["wav"].shape), "fs:", tts.fs)
