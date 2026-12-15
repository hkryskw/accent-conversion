#!/usr/bin/env python3
"""Train the Duration & F0 predictors on the stage-1 dataset and SAVE them for inference.

The HGB models are the temporary stand-ins for the neural head: they establish the
plumbing and a performance floor (val MAE 18.81 ms / 1.745 st) that the neural model
must beat later.

Saved to dataset/prosody_model/:
  dur.joblib  f0.joblib  vocab.json  meta.json
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
OUT = os.path.join(DS, "prosody_model")

CATS = ["phone", "prev_phone", "next_phone", "spk_id"]
NUMS = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
        "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur", "is_pause"]
NUMS_F0 = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
           "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur"]


def add_neighbours(df):
    df = df.sort_values(["utt_id", "idx"]).reset_index(drop=True)
    g = df.groupby("utt_id")
    df["prev_phone"] = g["phone"].shift(1).fillna("<s>")
    df["next_phone"] = g["phone"].shift(-1).fillna("</s>")
    df["prev_dur"] = g["dur_ms"].shift(1).fillna(df.dur_ms.median())
    return df


def build_vocab(df, train_mask):
    return {c: {v: i + 1 for i, v in enumerate(sorted(df.loc[train_mask, c].unique()))}
            for c in CATS}


def encode(df, vocab):
    return np.column_stack([
        df[c].map(vocab[c]).fillna(0).astype("float32").to_numpy() for c in CATS])


def main():
    os.makedirs(OUT, exist_ok=True)
    df = add_neighbours(pd.read_parquet(os.path.join(DS, "pairs.parquet")))
    tr = (df.split == "train").to_numpy()
    va = (df.split == "val").to_numpy()
    vocab = build_vocab(df, tr)

    # ---- duration
    X = np.column_stack([encode(df, vocab), df[NUMS].to_numpy(dtype="float32")])
    cat_mask = [True] * len(CATS) + [False] * len(NUMS)
    m = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    m.fit(X[tr], df.log_dur.to_numpy()[tr])
    pred_ms = np.exp(m.predict(X[va]))
    y_ms = df.dur_ms.to_numpy()[va]
    dur_mae = float(np.mean(np.abs(y_ms - pred_ms)))
    joblib.dump(m, os.path.join(OUT, "dur.joblib"))

    # ---- f0 (voiced, non-pause)
    d = df[df.voiced & ~df.is_pause]
    trf = (d.split == "train").to_numpy()
    vaf = (d.split == "val").to_numpy()
    Xf = np.column_stack([encode(d, vocab), d[NUMS_F0].to_numpy(dtype="float32")])
    cat_mask_f = [True] * len(CATS) + [False] * len(NUMS_F0)
    mf = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask_f, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    mf.fit(Xf[trf], d.f0_st.to_numpy()[trf])
    pf = mf.predict(Xf[vaf])
    yf = d.f0_st.to_numpy()[vaf]
    f0_mae = float(np.mean(np.abs(yf - pf)))
    f0_corr = float(np.corrcoef(yf, pf)[0, 1])
    joblib.dump(mf, os.path.join(OUT, "f0.joblib"))

    # ---- utterance-level duration check (what the bridge actually consumes)
    print("\n=== utterance total duration: predicted vs actual ===")
    trdf = df[tr].copy()
    trdf["pred_dur"] = np.exp(m.predict(X[tr]))
    gt = trdf.groupby("utt_id").agg(pred=("pred_dur", "sum"),
                                    actual=("dur_ms", "sum")).reset_index()
    # linear calibration on TRAIN (predictions are biased low; the bridge needs totals)
    A = np.vstack([gt.pred.to_numpy(), np.ones(len(gt))]).T
    slope, intercept = np.linalg.lstsq(A, gt.actual.to_numpy(), rcond=None)[0]
    print(f"  calibration (train): actual = {slope:.4f} * pred + {intercept:+.1f} ms")

    vdf = df[va].copy()
    vdf["pred_dur"] = np.exp(m.predict(X[va]))
    g = vdf.groupby(["utt_id", "spk_id"]).agg(pred=("pred_dur", "sum"),
                                              actual=("dur_ms", "sum")).reset_index()
    err = (g.pred - g.actual)
    print(f"  raw      : n_utts={len(g)} MAE={err.abs().mean():.1f} ms "
          f"MAPE={(err.abs()/g.actual).mean():.3%} bias={err.mean():+.1f} ms")
    cal = slope * g.pred + intercept
    cerr = cal - g.actual
    print(f"  calibrated: MAE={cerr.abs().mean():.1f} ms "
          f"MAPE={(cerr.abs()/g.actual).mean():.3%} bias={cerr.mean():+.1f} ms")
    dur_mae_utt = float(cerr.abs().mean())
    dur_mape_utt = float((cerr.abs() / g.actual).mean())

    meta = {
        "cats": CATS, "nums": NUMS, "nums_f0": NUMS_F0,
        "dur_val_mae_ms": round(dur_mae, 3),
        "f0_val_mae_st": round(f0_mae, 3),
        "f0_val_corr": round(f0_corr, 4),
        "utt_total_mape": round(dur_mape_utt, 4),
        "utt_total_mae_ms": round(dur_mae_utt, 1),
        "calibration": {"slope": float(slope), "intercept_ms": float(intercept)},
        "n_train_rows": int(tr.sum()),
    }
    with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n=== saved ===")
    print(json.dumps(meta, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
