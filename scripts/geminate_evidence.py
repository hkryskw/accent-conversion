#!/usr/bin/env python3
"""Geminate (促音) evidence: measure the closure itself.

A real っ between a vowel and a stop is a silent closure of roughly 40-70 ms. If we align
the audio to the hypothesis that CONTAINS a `cl` and then look at how long that `cl`
actually is (and how quiet it is), the presence of a geminate becomes a physical
measurement instead of a decoder guess. This is what should gate any automatic
deletion of a mora.
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
from align_phones import load_model, mel_of, ctc_viterbi  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

WORK = os.path.join(AC, "dataset", "testaudio_16k")
CKPTS = {
    "generic(aug)": os.path.join(AC, "dataset", "ctc", "ctc_model_aug.pt"),
    "session": os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt"),
}
CASES = [
    ("後ろに見てください.wav", "うしろにみってください", "みて  (no っ)"),
    ("後ろにみってください.wav", "うしろにみってください", "みって (has っ)"),
]


def spans_for(model, vocab, path, text):
    phones = [p["phone"] for p in phones_from_text(text)]
    idx = [vocab[p] for p in phones]
    m = mel_of(path)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    path_, sc = ctc_viterbi(lp, idx)
    down = 2
    fdur = (160 * down) / 16000
    T = len(path_)
    cent = []
    for i in range(len(phones)):
        fr = np.where(path_ == i)[0]
        cent.append(float(fr.mean()) if fr.size else np.nan)
    cent = np.array(cent)
    good = ~np.isnan(cent)
    if good.sum() >= 2:
        cent = np.interp(np.arange(len(phones)), np.where(good)[0], cent[good])
    b = np.empty(len(phones) + 1)
    b[0], b[-1] = 0, T
    for i in range(len(phones) - 1):
        b[i + 1] = 0.5 * (cent[i] + cent[i + 1])
    b = np.maximum.accumulate(np.clip(b, 0, T)) * fdur
    return phones, b


def closure_stats(wav, phones, bounds, target="cl"):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    out = []
    for i, p in enumerate(phones):
        if p != target:
            continue
        t0, t1 = bounds[i], bounds[i + 1]
        a, b = int(t0 * sr), int(t1 * sr)
        seg = y[a:b] if b > a else np.zeros(1, dtype="float32")
        rms = float(np.sqrt(np.mean(seg.astype("float64") ** 2)))
        # reference: the rms of the vowel right before the closure
        if i >= 1:
            p0, p1 = int(bounds[i - 1] * sr), int(bounds[i] * sr)
            ref = float(np.sqrt(np.mean(y[p0:p1].astype("float64") ** 2)))
        else:
            ref = rms
        out.append({"dur_ms": round((t1 - t0) * 1000, 1),
                    "rms": round(rms, 5),
                    "rel_db": round(20 * np.log10((rms + 1e-9) / (ref + 1e-9)), 1)})
    return out


for tag, ck in CKPTS.items():
    model, vocab, down = load_model(ck)
    print(f"\n=== {tag} ===")
    for fname, text, note in CASES:
        p = os.path.join(WORK, os.path.splitext(fname)[0] + ".wav")
        phones, bounds = spans_for(model, vocab, p, text)
        st = closure_stats(p, phones, bounds)
        print(f"  {note:18} cl segments={len(st)}")
        for s in st:
            print(f"      duration {s['dur_ms']:6.1f} ms   level {s['rel_db']:+6.1f} dB "
                  f"relative to the preceding vowel")
