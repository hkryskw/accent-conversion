#!/usr/bin/env python3
"""Validate the aligner against JVS ground-truth phoneme boundaries.

The CTC model was trained on the same labels, so this measures the alignment error we
can expect on a new speaker (mean boundary error in ms), which is the accuracy that
Route F's prosody surgery depends on.
"""
import argparse
import glob
import json
import os
import random
import re

import numpy as np

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
AC = "/mnt/d/自研模型/accent-conversion"
import sys
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402


def transcript(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                uid, t = line.split(":", 1)
                out[uid.strip()] = t.strip()
    return out


def lab_spans(path):
    spans = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            a = line.split()
            if len(a) >= 3:
                spans.append({"phone": a[2], "start": float(a[0]), "end": float(a[1])})
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model.pt"))
    args = ap.parse_args()

    files = []
    for spk in ("jvs001", "jvs031", "jvs050"):
        d = os.path.join(ROOT, spk, "parallel100")
        if not os.path.isdir(d):
            continue
        tr = transcript(os.path.join(d, "transcripts_utf8.txt"))
        for lab in sorted(glob.glob(os.path.join(d, "lab", "mon", "*.lab")))[:7]:
            utt = os.path.basename(lab)[:-4]
            if utt in tr:
                files.append((spk, utt, lab, os.path.join(d, "wav24kHz16bit", utt + ".wav"),
                              os.path.join(d, "transcripts_utf8.txt")))
    random.seed(args.seed)
    files = files[: args.n]

    errs, per_utt = [], []
    for spk, utt, lab, wav, trp in files:
        text = transcript(trp)[utt]
        gt = lab_spans(lab)
        try:
            pred, score = align(wav, text, args.ckpt)
        except SystemExit as e:
            print(f"  {spk}/{utt}: {e}")
            continue
        n = min(len(gt), len(pred))
        e0 = [abs(pred[i]["start"] - gt[i]["start"]) for i in range(n)
              if pred[i]["start"] is not None]
        e1 = [abs(pred[i]["end"] - gt[i]["end"]) for i in range(n)
              if pred[i]["end"] is not None]
        if not e0:
            continue
        m = (np.mean(e0) + np.mean(e1)) / 2 * 1000
        errs.append(m)
        per_utt.append({"spk": spk, "utt": utt, "n": n, "mean_err_ms": round(m, 1),
                        "score": round(score, 2)})
        print(f"  {spk}/{utt}: phones={n} mean boundary error {m:.1f} ms (score {score:.1f})")

    if errs:
        print(f"\nMEAN boundary error = {np.mean(errs):.1f} ms over {len(errs)} utterances"
              f"  (median {np.median(errs):.1f} ms)")
        json.dump(per_utt, open(os.path.join(AC, "dataset", "ctc", "align_eval.json"),
                                "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
