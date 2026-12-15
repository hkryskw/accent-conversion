#!/usr/bin/env python3
"""Score the local repair: timbre similarity, ASR, and how much of the original survived."""
import glob
import json
import os
import re
import subprocess
import sys
import unicodedata

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
ORIG = "/mnt/d/自研模型/test-audio/後ろにみってください.wav"
FINAL = os.path.join(AC, "baseline_outputs", "local_repair", "4_local_repaired.wav")
SELF = glob.glob(os.path.join(AC, "baseline_outputs", "local_repair", "sv_selfref",
                              "*.wav"))[0]
CROSS = glob.glob(os.path.join(AC, "baseline_outputs", "tts_mid", "sv", "*.wav"))[0]


def emb_fn():
    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi
    from modules.campplus.DTDNN import CAMPPlus
    w = glob.glob("/mnt/d/自研模型/seed-vc/checkpoints/**/campplus_cn_common.bin",
                  recursive=True)[0]
    m = CAMPPlus(feat_dim=80, embedding_size=192)
    m.load_state_dict(torch.load(w, map_location="cpu"))
    m.eval().cuda()

    import torch as T

    @T.no_grad()
    def emb(p):
        y, sr = sf.read(p, dtype="float32")
        y = T.from_numpy(y.mean(axis=1) if y.ndim > 1 else y).unsqueeze(0)
        if sr != 16000:
            y = torchaudio.functional.resample(y, sr, 16000)
        f = kaldi.fbank(y.cuda(), num_mel_bins=80, dither=0, sample_frequency=16000)
        f = f - f.mean(dim=0, keepdim=True)
        return T.nn.functional.normalize(m(f.unsqueeze(0)), dim=-1)[0].cpu().numpy()
    return emb


def asr(p):
    o = "/tmp/fin.json"
    subprocess.run(["/root/mlenv/bin/python",
                    os.path.join(AC, "scripts", "ac_asr.py"), o, p],
                   capture_output=True, text=True)
    d = json.load(open(o, encoding="utf-8"))
    e = d[0] if isinstance(d, list) else list(d.values())[0]
    return (e["text"] if isinstance(e, dict) else str(e)).strip()


def cer(h, r):
    import jiwer

    def n(s):
        s = unicodedata.normalize("NFKC", s)
        return re.sub(r"[\s、。,.!?！？「」『』（）()・…ー~〜]", "", s)
    return jiwer.cer(n(r), n(h)) if h else 1.0


def main():
    emb = emb_fn()
    ref = emb(ORIG)
    print(f"{'file':26} {'cos':>6}")
    for tag, p in (("selfref repair", SELF), ("cross-sentence (s10)", CROSS),
                   ("local repaired", FINAL)):
        print(f"{tag:26} {float(np.dot(emb(p), ref)):6.3f}")
    print()
    for tag, p in (("original (wrong)", ORIG), ("selfref repair", SELF),
                   ("local repaired", FINAL)):
        print(f"{tag:26} asr: {asr(p)}")
    print(f"\nreference pronunciation: うしろにみてください")


if __name__ == "__main__":
    main()
