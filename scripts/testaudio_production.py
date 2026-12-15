#!/usr/bin/env python3
"""Production session model for test-audio + greedy vs LM-beam comparison.

Focus: the みて / みって minimal pair, where a spurious 促音 is the dangerous error
(it would make the surgery delete a mora that the learner never said).
"""
import json
import os
import subprocess
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
import pickle  # noqa: E402
import torch  # noqa: E402
from align_phones import load_model, mel_of  # noqa: E402
from decode_phones import beam_decode  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

D = "/mnt/d/自研模型/test-audio"
WORK = os.path.join(AC, "dataset", "testaudio_16k")
SESS = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
LM = os.path.join(AC, "dataset", "ctc", "phone_lm.pkl")
OUTJ = os.path.join(AC, "dataset", "testaudio_production.json")

CASES = [
    ("後ろに見てください.wav", "うしろにみてください", "correct: single て"),
    ("後ろにみってください.wav", "うしろにみってください", "wrong: extra っ (みって)"),
    ("インターネットってなに1.wav", "インターネットってなに", "sokuon + long vowel"),
    ("インターネットってなに2.wav", "インターネットってなに", "sokuon + long vowel"),
    ("インターネットってなに3.wav", "インターネットってなに", "sokuon + long vowel"),
    ("インターネットってなに4.wav", "インターネットってなに", "sokuon + long vowel"),
    ("前に進んでください.wav", "まえにすすんでください", "moraic nasal ん"),
]


def greedy(ckpt, path):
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


def lmbox(ckpt, path, lm, alpha=0.6, beta=0.4, beam=16):
    model, vocab, down = load_model(ckpt)
    inv = {v: k for k, v in vocab.items()}
    m = mel_of(path)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    phones, _ = beam_decode(lp, vocab, inv, lm, alpha, beta, beam, 5)
    return phones


def edit(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    d[:, 0] = np.arange(len(a) + 1)
    d[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(d[len(a), len(b)])


def main():
    texts = {f: t for f, t, _ in CASES}
    sj = "/tmp/testaudio_session.json"
    json.dump(texts, open(sj, "w", encoding="utf-8"), ensure_ascii=False)
    print("=== adapting on all 7 files ===")
    subprocess.run([sys.executable, os.path.join(SCRIPTS, "adapt_session.py"),
                    "--dir", WORK, "--transcripts", sj, "--ckpt",
                    os.path.join(AC, "dataset", "ctc", "ctc_model_aug.pt"),
                    "--out", SESS, "--epochs", "20", "--lr", "5e-4"],
                   check=True, capture_output=True)

    lm = pickle.load(open(LM, "rb"))
    rows = []
    print(f"\n{'file':32} {'PER':>6} {'cl':>7}  note")
    for fname, text, note in CASES:
        p = os.path.join(WORK, os.path.splitext(fname)[0] + ".wav")
        tgt = [q["phone"] for q in phones_from_text(text)]
        g = greedy(SESS, p)
        lb = lmbox(SESS, p, lm)
        rows.append({"file": fname, "note": note, "target": tgt,
                     "greedy": g, "lm": lb,
                     "per_greedy": round(edit(g, tgt) / len(tgt), 3),
                     "per_lm": round(edit(lb, tgt) / len(tgt), 3),
                     "cl_target": tgt.count("cl"),
                     "cl_greedy": g.count("cl"), "cl_lm": lb.count("cl")})
        print(f"{fname:32} {rows[-1]['per_greedy']:6.3f} "
              f"{tgt.count('cl')}->{g.count('cl')}/{lb.count('cl')}  {note}")
        print(f"    greedy: {' '.join(g)}")
        print(f"    lm    : {' '.join(lb)}")

    json.dump(rows, open(OUTJ, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nmean PER greedy={np.mean([r['per_greedy'] for r in rows]):.3f} "
          f"lm={np.mean([r['per_lm'] for r in rows]):.3f}")
    print("written ->", OUTJ)


if __name__ == "__main__":
    main()
