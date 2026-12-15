#!/usr/bin/env python3
"""Smoke-test the BigVGAN path on a cached JVS mel before P4 depends on it."""
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
CT = os.path.join(AC, "dataset", "ctc", "manifest.jsonl")
import json  # noqa: E402

rows = [json.loads(l) for l in open(CT, encoding="utf-8")]
row = rows[0]
mel_path = os.path.join(AC, "dataset", "mel22", row["utt_id"].replace("/", "_") + ".npy")
mel = np.load(mel_path).astype("float32")
print("mel", mel.shape, "mean", mel.mean())

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.bigvgan import bigvgan  # noqa: E402

voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                      use_cuda_kernel=False)
voc.remove_weight_norm()
voc = voc.eval().cuda()

with torch.no_grad():
    m = torch.from_numpy(mel).unsqueeze(0).cuda()
    wav = voc(m).squeeze().cpu().numpy()

out = os.path.join(AC, "baseline_outputs", "vocoder_smoke.wav")
os.makedirs(os.path.dirname(out), exist_ok=True)
sf.write(out, wav, 22050)
print("wrote", out, f"{len(wav)/22050:.2f}s  peak={np.abs(wav).max():.3f}")
print("target text for this utterance:")
u = row["utt_id"]
for line in open("/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/transcripts_utf8.txt",
                 encoding="utf-8"):
    if line.startswith(u.split("_")[-1] + ":"):
        print("  ", line.split(":", 1)[1].strip())
