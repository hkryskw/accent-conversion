#!/usr/bin/env python3
"""Measure the already-generated iteration files (no re-synthesis)."""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

TEXTS = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                       encoding="utf-8"))
OUT = os.path.join(AC, "samples/iter_test")


def groups_of(wav, text):
    prep = jp.prepare_learner_audio(wav)
    spans, _ = SR.align(prep, text, SR.CKPT)
    return jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                           if s["start"] is not None])


cases = {
    "long13": ([ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                          encoding="utf-8") if ln.strip()],
               None),
    "rec16": (["見て見て、あのさ、この飼い主は"], None),
    "s01": ([TEXTS["s01.wav"]], E.centre(E.native_distribution("VOICEACTRESS100_001")["median"])),
}
for name, (parts, target) in cases.items():
    text = "".join(parts)
    if target is None:
        target = E.centre(np.concatenate([predict_sentence_contour(p) for p in parts]))
    print(f"\n=== {name} ===")
    print(f"  {'variant':10} {'r':>7} {'rmse':>6} {'crest>4':>7} {'flat':>8} {'peak':>7}")
    orig = {"long13": os.path.join(AC, "samples/long1/long13.wav"),
            "rec16": os.path.join(AC, "samples/rec16/rec16.wav"),
            "s01": os.path.join(AC, "my_shadowing_16k/s01.wav")}[name]
    for mode in ("original", "low", "full"):
        for it in ([0] if mode == "original" else [1, 2, 3]):
            if mode == "original":
                p = orig
                label = "original"
            else:
                p = os.path.join(OUT, f"{name}_{mode}_iter{it}.wav")
                label = f"{mode}{it}"
            g = groups_of(p, text)
            st = E.centre(E.robust_contour(p, g))
            r = E.pearson(st, target)
            rm = E.rmse(st, target)
            q = E.quality(p)
            print(f"  {label:10} {r:+7.3f} {rm:6.2f} {q['crest_gt4_frames']:7d} "
                  f"{q.get('spectral_flatness', float('nan')):8.5f} {q['peak']:7.4f}")
