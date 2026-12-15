#!/usr/bin/env python3
"""Leave-one-out evaluation on the learner's minimal-pair test set.

Seven files is too few to trust an in-sample number, so we adapt on six and test the
seventh, rotating. This measures whether the aligner generalises WITHIN a session,
which is the real question for using these recordings as training data.
"""
import json
import os
import subprocess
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
BASE = os.path.join(AC, "dataset", "ctc", "ctc_model_aug.pt")
OUT = os.path.join(AC, "dataset", "testaudio_loo.json")

CASES = [
    ("後ろに見てください.wav", "うしろにみてください", "correct single て"),
    ("後ろにみってください.wav", "うしろにみってください", "extra っ (みって)"),
    ("インターネットってなに1.wav", "インターネットってなに", "sokuon+long"),
    ("インターネットってなに2.wav", "インターネットってなに", "sokuon+long"),
    ("インターネットってなに3.wav", "インターネットってなに", "sokuon+long"),
    ("インターネットってなに4.wav", "インターネットってなに", "sokuon+long"),
    ("前に進んでください.wav", "まえにすすんでください", "moraic nasal"),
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


def decode(ckpt, path):
    model, vocab, down = load_model(ckpt)
    inv = {v: k for k, v in vocab.items()}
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
    os.makedirs(WORK, exist_ok=True)
    files = {}
    for fname, text, note in CASES:
        src = os.path.join(D, fname)
        dst = os.path.join(WORK, os.path.splitext(fname)[0] + ".wav")
        normalise_file(src, dst)
        files[fname] = dst

    results = []
    for held in range(len(CASES)):
        held_name = CASES[held][0]
        train = {CASES[i][0]: CASES[i][1] for i in range(len(CASES)) if i != held}
        sj = "/tmp/loo_train.json"
        json.dump(train, open(sj, "w", encoding="utf-8"), ensure_ascii=False)
        out = "/tmp/loo_model.pt"
        subprocess.run([sys.executable, os.path.join(SCRIPTS, "adapt_session.py"),
                        "--dir", WORK, "--transcripts", sj, "--ckpt", BASE,
                        "--out", out, "--epochs", "10", "--lr", "5e-4"],
                       check=True, capture_output=True)
        fname, text, note = CASES[held]
        tgt = [p["phone"] for p in phones_from_text(text)]
        hyp = decode(out, files[fname])
        per = edit(hyp, tgt) / max(len(tgt), 1)
        results.append({"file": fname, "note": note, "per": round(per, 3),
                        "cl_target": tgt.count("cl"), "cl_hyp": hyp.count("cl"),
                        "target": tgt, "hyp": hyp})
        match = "OK" if tgt.count("cl") == hyp.count("cl") else "MISMATCH"
        print(f"{fname:34} PER={per:.3f}  cl {tgt.count('cl')}->{hyp.count('cl')} {match}")
        print(f"    hyp: {' '.join(hyp)}")

    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nmean PER (leave-one-out) = {np.mean([r['per'] for r in results]):.3f}")
    print(f"cl count correct on {sum(1 for r in results if r['cl_target']==r['cl_hyp'])}/7")
    print("written ->", OUT)


if __name__ == "__main__":
    main()
