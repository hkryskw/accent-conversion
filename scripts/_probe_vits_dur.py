#!/usr/bin/env python3
"""Inspect the VITS duration vector per token."""
import glob
import os

import torch

LOCAL = "/mnt/d/自研模型/espnet_models/jvs001_vits"
cfg = glob.glob(os.path.join(LOCAL, "**", "config.yaml"), recursive=True)
ck = glob.glob(os.path.join(LOCAL, "**", "*.pth"), recursive=True)
from espnet2.bin.tts_inference import Text2Speech

tts = Text2Speech(train_config=cfg[0], model_file=ck[0], device="cpu")
TEXT = "見て見て、あのさ、この飼い主は"
toks = tts.preprocess_fn.tokenizer.text2tokens(TEXT)
with torch.no_grad():
    res = tts(TEXT)
dur = res["duration"]
print("wav frames:", res["wav"].shape, " fs", tts.fs)
print("dur:", dur.tolist() if hasattr(dur, "tolist") else dur)
print("sum dur:", int(dur.sum()))
print("tokens:", toks)
