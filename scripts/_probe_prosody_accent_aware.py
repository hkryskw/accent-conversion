#!/usr/bin/env python3
"""Is the existing JVS prosody predictor ACCENT-AWARE?

The user proposes training a "standard" from JVS and judging deviations against it.
Good news: such a model already exists (dataset/prosody_model, 787k rows, F0 corr 0.806,
utterance-duration MAPE 3.7%). The question that decides whether it can serve as the
standard for SENTENCE ACCENT is narrower:

    can it tell 橋 (odaka) from 箸 (atamadaka)?

Both are ハシ, same phones, same speaker -> if the predicted contours are identical, the
model is accent-blind and cannot judge accent, no matter how good its average error is.

Decisive test: minimal pairs through the existing predictor.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from pitch_transfer import load_predictors, predict  # noqa: E402
from prosody_features import phones_from_text        # noqa: E402

vocab, meta, dur, f0m, spk = load_predictors()
SPK = "jvs001"

PAIRS = [
    ("橋", "箸"),        # ハシ: odaka[2] vs atamadaka[1]
    ("雨", "飴"),        # アメ: atamadaka[1] vs heiban[0]
    ("花", "鼻"),        # ハナ: odaka[2] vs heiban[0]
]

print("=" * 78)
print("A. do the HTS accent features (a_prev/a_cur/a_next) differ within a pair?")
print("=" * 78)
for w1, w2 in PAIRS:
    print(f"\n--- {w1} vs {w2}")
    for w in (w1, w2):
        ph = phones_from_text(w)
        feats = [(p["phone"], p["a_prev"], p["a_cur"], p["a_next"],
                  p["f_mora"], p["f_ap"]) for p in ph]
        print(f"  {w:3} " + "  ".join(f"{a}({b},{c},{d})" for a, b, c, d, _, _ in feats))
        print(f"      f_mora/f_ap: {[(p['phone'], p['f_mora'], p['f_ap']) for p in ph]}")

print()
print("=" * 78)
print("B. predicted per-phone F0 (semitones) for each member of the pair")
print("=" * 78)
for w1, w2 in PAIRS:
    print(f"\n--- {w1} vs {w2}")
    preds = {}
    for w in (w1, w2):
        ph = phones_from_text(w)
        out, total = predict(ph, vocab, meta, dur, f0m, spk, SPK)
        preds[w] = (out, total)
        st = " ".join(f"{p['phone']}:{p['f0_st']:+.2f}" for p in out)
        print(f"  {w:3} predF0st = {st}")
        print(f"      total {total:.1f} ms")
    a = [round(p["f0_st"], 4) for p in preds[w1][0]]
    b = [round(p["f0_st"], 4) for p in preds[w2][0]]
    if a == b:
        print(f"  >>> IDENTICAL predictions -> model is ACCENT-BLIND for this pair")
    else:
        d = [abs(x - y) for x, y in zip(a, b)]
        print(f"  >>> differs, max |Δ| = {max(d):.3f} st")
