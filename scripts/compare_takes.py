#!/usr/bin/env python3
"""Compare several takes of one sentence against the native template, side by side.

Usage:
    python compare_takes.py VOICEACTRESS100_003 take1.wav take2.wav ...
Prints per-mora target vs each take, the correlation for each, and the deltas.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")


def contour_for(path, text):
    p = jp.prepare_learner_audio(path)
    spans, score = align(p, text, CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    return jp.mora_f0_st(p, g), score


def main():
    utt = sys.argv[1]
    paths = sys.argv[2:]
    db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"), allow_pickle=True)
    tmpl = db[utt]
    text = jp.transcripts()[utt]

    cols = {}
    for pth in paths:
        if not os.path.exists(pth):
            print(f"skip (missing): {pth}")
            continue
        v, score = contour_for(pth, text)
        a = v - np.nanmean(v) if len(v) else v
        ok = np.isfinite(a) & np.isfinite(tmpl) if len(a) == len(tmpl) else None
        r = (float(np.corrcoef(a[ok], tmpl[ok])[0, 1])
             if ok is not None and ok.sum() > 5 else float("nan"))
        d = np.diff(a)
        fin = np.where(np.isfinite(d))[0]
        falls = [int(i) + 1 for i in fin if d[i] <= -4.0]
        cols[os.path.basename(pth)] = a
        print(f"{os.path.basename(pth):46} r={r:+.3f}  falls={falls}  score={score:.1f}")

    print(f"\n{utt}  {len(tmpl)} morae")
    names = list(cols)
    hdr = f"{'#':>3} {'target':>7} " + " ".join(f"{n[-18:]:>19}" for n in names)
    print(hdr)
    for i in range(len(tmpl)):
        row = f"{i+1:3d} {tmpl[i]:+7.2f} "
        for n in names:
            v = cols[n]
            row += f"{v[i]:+19.2f} " if i < len(v) else f"{'--':>19} "
        print(row)

    print("\n平均绝对偏差（相对目标）:")
    for n in names:
        v = cols[n]
        m = min(len(v), len(tmpl))
        dev = np.abs(v[:m] - tmpl[:m])
        print(f"  {n:46} {np.nanmean(dev):.2f} st")


if __name__ == "__main__":
    main()
