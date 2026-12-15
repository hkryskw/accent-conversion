#!/usr/bin/env python3
"""Assemble the mitte repair demo: wrong take vs TTS vs TTS+Seed-VC, with CER and cos."""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
OUT = os.path.join(AC, "baseline_outputs", "mitte_repair")
os.makedirs(OUT, exist_ok=True)
CORRECT = "うしろにみてください"


def asr(path):
    o = "/tmp/mr.json"
    subprocess.run(["/root/mlenv/bin/python", os.path.join(SCRIPTS, "ac_asr.py"),
                    o, path], capture_output=True, text=True)
    d = json.load(open(o, encoding="utf-8"))
    e = d[0] if isinstance(d, list) else list(d.values())[0]
    return (e["text"] if isinstance(e, dict) else str(e)).strip()


def cer(hyp, ref):
    import re
    import unicodedata

    import jiwer

    def n(s):
        s = unicodedata.normalize("NFKC", s)
        return re.sub(r"[\s、。,.!?！？「」『』（）()・…ー~〜]", "", s)
    return jiwer.cer(n(ref), n(hyp)) if hyp else 1.0


def cos_to(path, ref):
    sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
    import soundfile as sf
    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi
    from modules.campplus.DTDNN import CAMPPlus

    w = glob.glob("/mnt/d/自研模型/seed-vc/checkpoints/**/campplus_cn_common.bin",
                  recursive=True)[0]
    m = CAMPPlus(feat_dim=80, embedding_size=192)
    m.load_state_dict(torch.load(w, map_location="cpu"))
    m.eval().cuda()

    @torch.no_grad()
    def emb(p):
        y, sr = sf.read(p, dtype="float32")
        y = torch.from_numpy(y.mean(axis=1) if y.ndim > 1 else y).unsqueeze(0)
        if sr != 16000:
            y = torchaudio.functional.resample(y, sr, 16000)
        f = kaldi.fbank(y.cuda(), num_mel_bins=80, dither=0, sample_frequency=16000)
        f = f - f.mean(dim=0, keepdim=True)
        return torch.nn.functional.normalize(m(f.unsqueeze(0)), dim=-1)[0].cpu().numpy()

    return float(np.dot(emb(path), emb(ref)))


def main():
    src = {
        "1_original_wrong": "/mnt/d/自研模型/test-audio/後ろにみってください.wav",
        "2_tts_correct": os.path.join(AC, "baseline_outputs", "tts_mid",
                                      "mitte_correct.wav"),
    }
    sv = glob.glob(os.path.join(AC, "baseline_outputs", "tts_mid", "sv", "*.wav"))
    if sv:
        src["3_final_your_voice"] = sv[0]
    ref = os.path.join(AC, "my_shadowing_16k", "s10.wav")

    print(f"reference text: {CORRECT}\n")
    print(f"{'file':22} {'CER':>6} {'cos':>6}  asr")
    rows = []
    for tag, p in src.items():
        dst = os.path.join(OUT, tag + ".wav")
        shutil.copyfile(p, dst)
        h = asr(dst)
        c = cer(h, CORRECT)
        cs = cos_to(dst, ref) if "final" in tag else float("nan")
        print(f"{tag:22} {c:6.3f} {cs:6.3f}  {h}")
        rows.append({"tag": tag, "cer": c, "cos": cs, "asr": h})
    json.dump(rows, open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
