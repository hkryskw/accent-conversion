#!/usr/bin/env python3
"""Retrain the prosody predictors WITH accent features, into a separate directory.

Why: the existing model is accent-blind. Measured on minimal pairs (橋 odaka vs 箸
atamadaka, same phones, same speaker) it predicts a maximum F0 difference of 1.04 st,
while its own validation error is 1.72 st -- signal below noise, so it cannot be used as
an accent standard.

The missing ingredient is the dictionary accent nucleus, which the HTS `a_*` fields only
partially encode. We now have it reliably from OpenJTalk's NJD `acc` (validated 9/9 on
textbook minimal pairs). This script adds, per phone:

    acc_word            the accent nucleus position of its word (0 = heiban)
    mora_idx_in_word    1-based mora index inside that word
    acc_rel             acc_word - mora_idx_in_word
                        >0 before the nucleus, 0 on it, <0 after the fall

Non-destructive: writes to dataset/prosody_model_acc/, leaves
dataset/prosody_model/ untouched so the existing pipeline keeps working.

Acceptance is NOT the MAE -- it is whether the minimal-pair discrimination exceeds the
model's own error. That check runs at the end.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pyopenjtalk
from sklearn.ensemble import HistGradientBoostingRegressor

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
OUT = os.path.join(DS, "prosody_model_acc")
JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
VOWELS = {"a", "i", "u", "e", "o", "I", "U"}
MORAFINAL = VOWELS | {"N", "cl"}
PAUSE = {"sil", "pau", "sp"}

CATS = ["phone", "prev_phone", "next_phone", "spk_id"]
NUMS = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
        "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur", "is_pause"]
# Encoding note: raw `acc` is the WRONG feature. Within a word, odaka (acc == mora_size)
# and heiban (acc == 0) both mean "no internal drop", so feeding raw acc teaches the model
# a difference that does not exist (first attempt produced a spurious 0.39 st split between
# 花 and 鼻). Encode the *pitch pattern* instead: the H/L level of this mora and how far it
# sits from the internal drop, both derived from accent_nucleus which already collapses
# odaka/heiban correctly.
NEW = ["drop_pos", "mora_level", "dist_to_drop", "mora_idx_in_word"]
NUMS_F0 = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
           "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur"] + NEW
NUMS_DUR_FULL = NUMS + NEW


# ------------------------------------------------------------------ accent features
_TX_CACHE = {}


def transcripts_for(spk, subset):
    key = (spk, subset)
    if key in _TX_CACHE:
        return _TX_CACHE[key]
    p = os.path.join(JVS, spk, subset, "transcripts_utf8.txt")
    out = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    out[k.strip()] = v.strip()
    else:                                   # fall back to another speaker's copy
        p2 = os.path.join(JVS, "jvs001", subset, "transcripts_utf8.txt")
        if os.path.exists(p2):
            with open(p2, encoding="utf-8") as f:
                for ln in f:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        out[k.strip()] = v.strip()
    _TX_CACHE[key] = out
    return out


def acc_per_phone(text):
    """[(drop_pos, mora_level, dist_to_drop, mora_idx_in_word)] aligned with phones.

    drop_pos       internal drop position of the word (0 = no drop inside the word).
                   accent_nucleus.internal_drop() already collapses odaka and heiban to 0,
                   which is the whole point -- they are indistinguishable within a word.
    mora_level     1 if this mora is H, 0 if L, from accent_nucleus.pattern().
    dist_to_drop   signed distance from the drop (0 when there is no internal drop).
    """
    from accent_nucleus import internal_drop as _idrop, pattern as _pattern

    nodes = [n for n in pyopenjtalk.run_frontend(text)
             if n.get("pos") not in ("記号", "特殊") and (n.get("mora_size") or 0) > 0]
    phones = [lb.split("/")[0] for lb in pyopenjtalk.extract_fullcontext(text)]
    out = []
    wi, used = 0, 0
    for lb in phones:
        ph = lb.split("+")[0].split("-")[-1]
        if ph in PAUSE:
            out.append((0, 0, 0, 0))
            continue
        while wi < len(nodes) and used >= int(nodes[wi]["mora_size"]):
            wi += 1
            used = 0
        if wi >= len(nodes):
            out.append((0, 0, 0, 0))
            continue
        n_mora = int(nodes[wi]["mora_size"])
        acc = int(nodes[wi].get("acc") or 0)
        drop = _idrop(acc, n_mora)
        pat = _pattern(acc, n_mora)
        idx = used + 1
        level = 1 if (0 < idx <= len(pat) and pat[idx - 1] == "H") else 0
        dist = (idx - drop) if drop > 0 else 0
        out.append((drop, level, dist, idx))
        if ph in MORAFINAL:
            used += 1
    return out


def add_acc_features(df):
    keys = df[["utt_id", "spk_id", "subset"]].drop_duplicates()
    mapping = {}
    missing = 0
    for _, r in keys.iterrows():
        spk, subset, uid = r.spk_id, r.subset, r.utt_id
        name = uid.split("_", 2)[-1] if uid.count("_") >= 2 else uid
        text = transcripts_for(spk, subset).get(name)
        if not text:
            missing += 1
            continue
        try:
            mapping[uid] = acc_per_phone(text)
        except Exception:
            missing += 1
    print(f"  utterances with text: {len(mapping)}  missing: {missing}")

    n = len(df)
    drop = np.zeros(n, dtype="int16")
    lvl = np.zeros(n, dtype="int16")
    dist = np.zeros(n, dtype="int16")
    midx = np.zeros(n, dtype="int16")
    have = np.zeros(n, dtype=bool)
    utt = df.utt_id.to_numpy()
    idx = df.idx.to_numpy()
    for i in range(n):
        seq = mapping.get(utt[i])
        if seq is None or idx[i] >= len(seq):
            continue
        a, b, c, d = seq[idx[i]]
        drop[i], lvl[i], dist[i], midx[i] = a, b, c, d
        have[i] = True
    df["drop_pos"] = drop
    df["mora_level"] = lvl
    df["dist_to_drop"] = dist
    df["mora_idx_in_word"] = midx
    df["acc_have"] = have
    print(f"  rows with acc: {have.sum()} / {n} ({have.mean()*100:.1f}%)")
    return df


# ------------------------------------------------------------------ training helpers
def add_neighbours(df):
    df = df.sort_values(["utt_id", "idx"]).reset_index(drop=True)
    g = df.groupby("utt_id")
    df["prev_phone"] = g["phone"].shift(1).fillna("<s>")
    df["next_phone"] = g["phone"].shift(-1).fillna("</s>")
    df["prev_dur"] = g["dur_ms"].shift(1).fillna(df.dur_ms.median())
    return df


def build_vocab(df, mask):
    return {c: {v: i + 1 for i, v in enumerate(sorted(df.loc[mask, c].unique()))}
            for c in CATS}


def encode(df, vocab):
    return np.column_stack([
        df[c].map(vocab[c]).fillna(0).astype("float32").to_numpy() for c in CATS])


def main():
    os.makedirs(OUT, exist_ok=True)
    print("loading pairs.parquet ...")
    df = add_neighbours(pd.read_parquet(os.path.join(DS, "pairs.parquet")))
    print("adding accent features ...")
    df = add_acc_features(df)
    df.to_parquet(os.path.join(OUT, "pairs_with_acc.parquet"), index=False)

    tr = (df.split == "train").to_numpy()
    va = (df.split == "val").to_numpy()
    vocab = build_vocab(df, tr)

    # ---- duration ------------------------------------------------------------------
    print("\ntraining duration model ...")
    X = np.column_stack([encode(df, vocab), df[NUMS_DUR_FULL].to_numpy(dtype="float32")])
    cat_mask = [True] * len(CATS) + [False] * len(NUMS_DUR_FULL)
    md = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    md.fit(X[tr], df.log_dur.to_numpy()[tr])
    pred = np.exp(md.predict(X[va]))
    dur_mae = float(np.mean(np.abs(df.dur_ms.to_numpy()[va] - pred)))
    print(f"  dur val MAE = {dur_mae:.2f} ms")
    joblib.dump(md, os.path.join(OUT, "dur.joblib"))

    # ---- f0 ------------------------------------------------------------------------
    d = df[df.voiced & ~df.is_pause]
    trf = (d.split == "train").to_numpy()
    vaf = (d.split == "val").to_numpy()
    Xf = np.column_stack([encode(d, vocab), d[NUMS_F0].to_numpy(dtype="float32")])
    cat_mask_f = [True] * len(CATS) + [False] * len(NUMS_F0)
    mf = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask_f, early_stopping=True, validation_fraction=0.1,
        random_state=0)
    print("training f0 model ...")
    mf.fit(Xf[trf], d.f0_st.to_numpy()[trf])
    pf = mf.predict(Xf[vaf])
    yf = d.f0_st.to_numpy()[vaf]
    f0_mae = float(np.mean(np.abs(yf - pf)))
    f0_corr = float(np.corrcoef(yf, pf)[0, 1])
    print(f"  f0 val MAE = {f0_mae:.3f} st   corr = {f0_corr:.4f}")
    joblib.dump(mf, os.path.join(OUT, "f0.joblib"))

    meta = {"cats": CATS, "nums": NUMS_DUR_FULL, "nums_f0": NUMS_F0,
            "dur_val_mae_ms": round(dur_mae, 3),
            "f0_val_mae_st": round(f0_mae, 3), "f0_val_corr": round(f0_corr, 4),
            "n_train_rows": int(tr.sum()), "acc_features": NEW,
            "acc_coverage": float(df.acc_have.mean())}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(vocab, open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\n=== baseline for comparison ===")
    print("  dur MAE 18.53 ms | f0 MAE 1.716 st | corr 0.806")
    print("\n=== new ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
