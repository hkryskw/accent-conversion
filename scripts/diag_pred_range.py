#!/usr/bin/env python3
"""Is the prosody model exaggerating on s07? Compare predicted F0 swing vs the
real natives'/learner's swing for the same sentences."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
MODEL_DIR = os.path.join(DS, "prosody_model")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prosody_features import phones_from_text  # noqa: E402
from pitch_transfer import predict  # noqa: E402


def main():
    vocab = json.load(open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(MODEL_DIR, "dur.joblib"))
    f0m = joblib.load(os.path.join(MODEL_DIR, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))

    texts = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                           encoding="utf-8"))
    print(f"{'file':10}{'n_ph':>5}{'pred_range_st':>15}{'pred_p97':>10}{'pred_p03':>10}"
          f"{'pred_max_step':>15}")
    print("-" * 66)
    for name in sorted(texts):
        phones = phones_from_text(texts[name])
        preds, _ = predict(phones, vocab, meta, dur, f0m, spk, "jvs001")
        st = np.array([p["f0_st"] for p in preds])
        steps = np.abs(np.diff(st))
        rng = np.percentile(st, 97) - np.percentile(st, 3)
        print(f"{name:10}{len(preds):>5}{rng:>15.2f}{np.percentile(st,97):>10.2f}"
              f"{np.percentile(st,3):>10.2f}{steps.max():>15.2f}")


if __name__ == "__main__":
    main()
