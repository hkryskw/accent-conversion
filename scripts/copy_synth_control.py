#!/usr/bin/env python3
"""Copy-synthesis control: can BigVGAN reconstruct intelligible speech from REAL mel?

Path A: real mel -> BigVGAN (no normalisation)
Path B: real mel -> normalise by MEAN/STD -> denormalise -> BigVGAN (round trip)

If A is intelligible but the model output is not, the model is the problem. If A is also
unintelligible, the vocoder or the mel scaling is broken.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_fs2_joint import mel22_of, SR  # noqa: E402

AUD = os.path.join(AC, "baseline_outputs", "copy_synth")
os.makedirs(AUD, exist_ok=True)
D16 = os.path.join(AC, "my_shadowing_16k")
TEXT = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))["s10.wav"]


def asr(path):
    out = "/tmp/cs_asr.json"
    subprocess.run(["/root/mlenv/bin/python", os.path.join(SCRIPTS, "ac_asr.py"),
                    out, path], capture_output=True, text=True)
    if not os.path.exists(out):
        return ""
    d = json.load(open(out, encoding="utf-8"))
    e = d[0] if isinstance(d, list) else list(d.values())[0]
    return e["text"] if isinstance(e, dict) else str(e)


def cer(hyp, ref):
    import re
    import unicodedata

    import jiwer

    def n(s):
        s = unicodedata.normalize("NFKC", s)
        return re.sub(r"[\s、。,.!?！？「」『』（）()・…ー~〜]", "", s)
    return jiwer.cer(n(ref), n(hyp)) if hyp else 1.0


def vocode(mel, out):
    sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
    from modules.bigvgan import bigvgan
    v = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                        use_cuda_kernel=False)
    v.remove_weight_norm()
    v = v.eval().cuda()
    with torch.no_grad():
        w = v(mel.transpose(1, 2).cuda()).squeeze().detach().cpu().numpy()
    pk = float(np.abs(w).max())
    if pk > 0.7:
        w = w / pk * 0.7
    r = float(np.sqrt((w ** 2).mean()) + 1e-12)
    w = w * (0.1 / r)                       # bring it to a normal listening level
    pk = float(np.abs(w).max())
    if pk > 0.95:
        w = w / pk * 0.95
    sf.write(out, w, SR)
    y, _ = sf.read(out, dtype="float32")
    return float(np.abs(y).max()), 20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-12)


def main():
    mel = mel22_of(os.path.join(D16, "s10.wav"))          # (T, 80) physical log-mel
    mean = np.load(os.path.join(AC, "checkpoints", "mel_mean.npy"))
    std = np.load(os.path.join(AC, "checkpoints", "mel_std.npy"))
    print(f"real mel {tuple(mel.shape)} mean {float(mel.mean()):.2f}")

    a = mel.unsqueeze(0)
    pk, rms = vocode(a, os.path.join(AUD, "A_real_mel.wav"))
    h = asr(os.path.join(AUD, "A_real_mel.wav"))
    print(f"A real mel        peak={pk:.3f} rms={rms:.1f}  CER={cer(h, TEXT):.3f}")
    print(f"  asr: {h}")

    b = ((mel - torch.tensor(mean)) / torch.tensor(std)) * torch.tensor(std) + \
        torch.tensor(mean)
    pk, rms = vocode(b.unsqueeze(0), os.path.join(AUD, "B_roundtrip.wav"))
    h = asr(os.path.join(AUD, "B_roundtrip.wav"))
    print(f"B round trip      peak={pk:.3f} rms={rms:.1f}  CER={cer(h, TEXT):.3f}")
    print(f"  asr: {h}")

    print(f"\nref: {TEXT}")


if __name__ == "__main__":
    main()
