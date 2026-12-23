#!/usr/bin/env python3
"""Does the BiGRU 'standard' agree with the OpenJTalk accent pattern? rec17 text test."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from seq_contour_predictor import predict_sentence_contour  # noqa: E402
import pyopenjtalk  # noqa: E402


def labels_pattern(text):
    """A-field gives per-mora position relative to nucleus (0 = nucleus)."""
    lbs = pyopenjtalk.extract_fullcontext(text)
    out = []
    seen = []
    for lb in lbs:
        f = lb.split("/")
        a = f[1].replace("A:", "") if len(f) > 1 else ""
        p = f[0].split("-")[-1].split("+")[0]
        if p == "sil":
            continue
        key = (p, a)
        if key != seen[-1:] if seen else True:
            pass
        # one entry per mora: track when 'a' changes
        if not out or out[-1][1] != a:
            out.append([p, a])
    # nucleus = the mora where the relative position is 0; position numbers step by 1
    return out


for text in ("心からの自信が満ちた", "見て見て、あのさ、この飼い主は"):
    print("=" * 70)
    print(text)
    pred = predict_sentence_contour(text)
    print("BiGRU (mean-centred st):", np.round(pred, 1))
    print("adjacent Δ:", np.round(np.diff(pred), 1))
    labs = labels_pattern(text)
    print("labels (phone, A-field):")
    for p, a in labs:
        print("   ", p, a)
