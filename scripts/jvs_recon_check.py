#!/usr/bin/env python3
"""Reconstruct a JVS validation utterance with the joint model.

If this is intelligible, the model and the inference path are fine and the failure is
specific to the learner's voice. If it is also garbage, the model produces bad mel.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_fs2_joint import FS2, mel22_of, SR, MEL22  # noqa: E402

CK = os.path.join(AC, "checkpoints", "fs2_joint.pt")
AUD = os.path.join(AC, "baseline_outputs", "jvs_recon")
os.makedirs(AUD, exist_ok=True)
ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"


def asr(path):
    out = "/tmp/jr.json"
    subprocess.run(["/root/mlenv/bin/python", os.path.join(SCRIPTS, "ac_asr.py"),
                    out, path], capture_output=True, text=True)
    d = json.load(open(out, encoding="utf-8"))
    e = d[0] if isinstance(d, list) else list(d.values())[0]
    return e["text"] if isinstance(e, dict) else str(e)


def main():
    ck = torch.load(CK, map_location="cpu")
    vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
    mean = np.load(os.path.join(AC, "checkpoints", "mel_mean.npy"))
    std = np.load(os.path.join(AC, "checkpoints", "mel_std.npy"))
    f0s = json.load(open(os.path.join(AC, "dataset", "f0_stats.json"), encoding="utf-8"))
    model = FS2(len(vocab) + 1, len(spk2id))
    model.load_state_dict(ck["model"])
    model.cuda().eval()

    sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
    from modules.bigvgan import bigvgan
    voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                          use_cuda_kernel=False)
    voc.remove_weight_norm()
    voc = voc.eval().cuda()

    df = pd.read_parquet(os.path.join(AC, "dataset", "pairs.parquet"))
    va = df[df["split"] == "val"]
    utt = va["utt_id"].iloc[0]
    g = va[va["utt_id"] == utt].sort_values("idx")
    spk = str(g["spk_id"].iloc[0])
    m0, s0 = f0s[spk]
    f0 = g["f0_hz"].to_numpy("float32")
    uv = (f0 > 0).astype("float32")
    fn = np.where(f0 > 0, (np.log(np.maximum(f0, 1e-3)) - m0) / s0, 0.0)

    ph = torch.tensor([[vocab[p] for p in g["phone"]]]).cuda()
    dur = torch.tensor([g["dur_ms"].to_numpy("float32").tolist()]).cuda()
    fn_t = torch.tensor([fn.tolist()], dtype=torch.float32).cuda()
    uv_t = torch.tensor([uv.tolist()], dtype=torch.float32).cuda()

    with torch.no_grad():
        out = model(ph, torch.tensor([spk2id[spk]]).cuda(), dur_ms=dur,
                    f0_norm=fn_t, uv=uv_t)["post"]
    mel = out * torch.as_tensor(std, dtype=torch.float32, device=out.device) + \
        torch.as_tensor(mean, dtype=torch.float32, device=out.device)
    with torch.no_grad():
        w = voc(mel.transpose(1, 2)).squeeze().detach().cpu().numpy()
    pk = float(np.abs(w).max())
    if pk > 0.7:
        w = w / pk * 0.7
    r = float(np.sqrt((w ** 2).mean()) + 1e-12)
    w = w * (0.1 / r)
    p = os.path.join(AUD, "jvs_recon.wav")
    sf.write(p, w, SR)

    # reference text from the JVS transcript
    subset = utt.split("_")[1]
    raw = "_".join(utt.split("_")[2:])
    ref = ""
    tr = os.path.join(ROOT, spk, subset, "transcripts_utf8.txt")
    for line in open(tr, encoding="utf-8"):
        if line.startswith(raw + ":"):
            ref = line.split(":", 1)[1].strip()
    hyp = asr(p)
    print(f"utterance: {utt}")
    print(f"  ref: {ref}")
    print(f"  asr: {hyp}")
    print(f"  peak {pk:.3f}")


if __name__ == "__main__":
    main()
