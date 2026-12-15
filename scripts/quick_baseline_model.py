#!/usr/bin/env python3
"""Quick feature-based baselines (HistGradientBoosting) to prove the context features
carry signal before spending GPU time on a neural Duration & F0 head.

Not the deliverable model — just a headroom check with the same inputs a neural head
would get (phone identity, neighbour phones, HTS accent/phrase context, position).
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")


def add_neighbours(df):
    df = df.sort_values(["utt_id", "idx"]).reset_index(drop=True)
    g = df.groupby("utt_id")
    df["prev_phone"] = g["phone"].shift(1).fillna("<s>")
    df["next_phone"] = g["phone"].shift(-1).fillna("</s>")
    df["prev_dur"] = g["dur_ms"].shift(1).fillna(df.dur_ms.median())
    return df


def encode(df, cats, train_mask):
    """Ordinal-encode categoricals using train-only vocab; unseen -> 0."""
    out = {}
    for c in cats:
        vocab = {v: i + 1 for i, v in enumerate(sorted(df.loc[train_mask, c].unique()))}
        out[c] = df[c].map(vocab).fillna(0).astype("int32").to_numpy()
    return out


def run_duration(df):
    cats = ["phone", "prev_phone", "next_phone", "spk_id"]
    nums = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
            "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur", "is_pause"]
    tr = (df.split == "train").to_numpy()
    va = (df.split == "val").to_numpy()
    enc = encode(df, cats, tr)
    X = np.column_stack([np.column_stack([enc[c] for c in cats]).astype("float32"),
                         df[nums].to_numpy(dtype="float32")])
    cat_mask = [True] * len(cats) + [False] * len(nums)
    y = df.log_dur.to_numpy()
    m = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    m.fit(X[tr], y[tr])
    pred = np.exp(m.predict(X[va]))
    y_ms = df.dur_ms.to_numpy()[va]
    return {
        "model": "HGB(phone+neighbour+speaker+HTS ctx)",
        "mae_ms": float(np.mean(np.abs(y_ms - pred))),
        "rmse_ms": float(np.sqrt(np.mean((y_ms - pred) ** 2))),
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
    }


def run_f0(df):
    d = df[df.voiced & ~df.is_pause].copy()
    cats = ["phone", "prev_phone", "next_phone", "spk_id"]
    nums = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
            "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur"]
    tr = (d.split == "train").to_numpy()
    va = (d.split == "val").to_numpy()
    enc = encode(d, cats, tr)
    X = np.column_stack([np.column_stack([enc[c] for c in cats]).astype("float32"),
                         d[nums].to_numpy(dtype="float32")])
    cat_mask = [True] * len(cats) + [False] * len(nums)
    y = d.f0_st.to_numpy()
    m = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    m.fit(X[tr], y[tr])
    pred = m.predict(X[va])
    return {
        "model": "HGB(phone+neighbour+speaker+HTS ctx)",
        "mae_st": float(np.mean(np.abs(y[va] - pred))),
        "corr": float(np.corrcoef(y[va], pred)[0, 1]),
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
    }


def main():
    df = pd.read_parquet(os.path.join(DS, "pairs.parquet"))
    df = add_neighbours(df)
    print(f"rows={len(df):,}")

    print("\n=== duration (val MAE in ms; trivial baseline was 26.55) ===")
    rd = run_duration(df)
    print(json.dumps(rd, indent=2))

    print("\n=== F0 in semitones (val; trivial baseline was 3.142 st) ===")
    rf = run_f0(df)
    print(json.dumps(rf, indent=2))

    with open(os.path.join(DS, "quick_baseline_results.json"), "w", encoding="utf-8") as f:
        json.dump({"duration": rd, "f0": rf}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
