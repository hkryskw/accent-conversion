#!/usr/bin/env python3
"""Evaluate the aligner/decoder on the user's minimal-pair test set.

Each file is level-normalised, decoded to a phone sequence and compared with the
expected sequence. Special attention to the pairs that differ by exactly one mora
(みて vs みって) and to 促音/長音/撥音 handling.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from align_phones import load_model, mel_of  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import normalise_file  # noqa: E402

D = "/mnt/d/自研模型/test-audio"
WORK = os.path.join(AC, "dataset", "testaudio_16k")

CASES = [
    ("後ろに見てください.wav", "うしろにみてください", "correct (single て)"),
    ("後ろにみってください.wav", "うしろにみってください", "WRONG (extra っ: みって)"),
    ("インターネットってなに1.wav", "インターネットってなに", "sokuon + long vowel"),
    ("インターネットってなに2.wav", "インターネットってなに", "sokuon + long vowel"),
    ("インターネットってなに3.wav", "インターネットってなに", "sokuon + long vowel"),
    ("インターネットってなに4.wav", "インターネットってなに", "sokuon + long vowel"),
    ("前に進んでください.wav", "まえにすすんでください", "moraic nasal ん"),
]


def edit(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    d[:, 0] = np.arange(len(a) + 1)
    d[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(d[len(a), len(b)])


def decode(model, vocab, inv, path):
    m = mel_of(path)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    idx = logits[0].argmax(-1).cpu().numpy()
    out, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            out.append(inv[k])
        prev = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model_aug.pt"))
    ap.add_argument("--tag", default="model")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    model, vocab, down = load_model(args.ckpt)
    inv = {v: k for k, v in vocab.items()}

    rows = []
    for fname, text, note in CASES:
        src = os.path.join(D, fname)
        if not os.path.exists(src):
            print(f"[skip] {fname}")
            continue
        dst = os.path.join(WORK, os.path.splitext(fname)[0] + ".wav")
        normalise_file(src, dst)
        tgt = [p["phone"] for p in phones_from_text(text)]
        hyp = decode(model, vocab, inv, dst)
        per = edit(hyp, tgt) / max(len(tgt), 1)
        n_cl_t = tgt.count("cl")
        n_cl_h = hyp.count("cl")
        rows.append({"file": fname, "note": note, "text": text,
                     "target": tgt, "hyp": hyp, "per": round(per, 3),
                     "cl_target": n_cl_t, "cl_hyp": n_cl_h})
        print(f"\n=== {fname}  [{note}]")
        print(f"  PER={per:.3f}  cl target={n_cl_t} hyp={n_cl_h}")
        print(f"  target({len(tgt)}): {' '.join(tgt)}")
        print(f"  hyp   ({len(hyp)}): {' '.join(hyp)}")

    if args.json:
        json.dump({"tag": args.tag, "ckpt": args.ckpt, "cases": rows},
                  open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\nwritten -> {args.json}")
    print(f"\nmean PER = {np.mean([r['per'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
