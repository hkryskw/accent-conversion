#!/usr/bin/env python3
"""Direction-3 demo step 1: native Japanese TTS (ESPnet VITS jvs001) for the rec16 text."""
import glob
import os

import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
OUT = os.path.join(AC, "samples/rec16/dir3")
os.makedirs(OUT, exist_ok=True)
TEXT = "見て見て、あのさ、この飼い主は"
LOCAL = "/mnt/d/自研模型/espnet_models/jvs001_vits"

cfg = glob.glob(os.path.join(LOCAL, "**", "config.yaml"), recursive=True)
ck = glob.glob(os.path.join(LOCAL, "**", "*.pth"), recursive=True)
print("config:", cfg)
print("ckpt  :", ck)
from espnet2.bin.tts_inference import Text2Speech  # noqa: E402
tts = Text2Speech(train_config=cfg[0], model_file=ck[0],
                  device="cuda" if torch.cuda.is_available() else "cpu")
with torch.no_grad():
    out = tts(TEXT)
wav = out["wav"].detach().cpu().numpy()
p = os.path.join(OUT, "tts.wav")
sf.write(p, wav, tts.fs)
print(f"TTS: {len(wav)/tts.fs:.2f}s sr={tts.fs} peak={abs(wav).max():.3f} -> {p}")
