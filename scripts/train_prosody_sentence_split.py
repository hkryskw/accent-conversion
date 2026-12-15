#!/usr/bin/env python3
"""Can a model learn the Japanese pitch standard from 100 speakers and generalise to
UNSEEN sentences? Correct experiment, after finding the leak.

The previous attempts trained with `df.split`, whose train and val sets share exactly the
100 parallel100 sentences (with different speakers). A model could therefore memorise each
sentence's average contour and still look good on validation -- which is why validation MAE
was healthy (1.71 st) while minimal pairs stayed indistinguishable and the `acc` feature
appeared useless.

This script fixes the protocol:
  * parallel100 only (the 100 sentences every speaker recorded)
  * split by SENTENCE: 80 train / 20 test, seed 0, so test sentences are never seen
  * same corrected accent encoding as train_prosody_with_acc.py (pitch PATTERN, not raw acc)
  * the metric that matters: correlation of the predicted contour with the native median
    contour of the held-out sentences
Baselines for context:
  * constant: predict the training mean for every phone
  * per-phone mean: predict each phone's training mean
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_prosody_with_acc import (add_acc_features, add_neighbours,  # noqa: E402
                                    build_vocab, encode, CATS, NEW)

SEED = 0
TEST_FRAC = 0.2
CAT_ALL = ["phone", "prev_phone", "next_phone", "spk_id"]
NUMS = ["a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
        "k_cur", "k_total", "k_phones", "pos_rel", "prev_dur"] + NEW


def main():
    df_all = pd.read_parquet(os.path.join(DS, "pairs.parquet"))
    # The TEST set must be parallel sentences (only they have a native median template and
    # a per-speaker set of versions). TRAINING needs no parallel structure at all: every
    # (text, prosody) utterance is a sample. So train on everything except the held-out
    # parallel sentences -- using only the 80 parallel ones would waste 2800+ sentences.
    par = df_all[df_all.subset == "parallel100"]
    sents = sorted(par.utt_id.str.split("_", n=2).str[-1].unique())
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(sents))
    n_te = int(round(TEST_FRAC * len(sents)))
    test_s = {sents[i] for i in perm[:n_te]}
    print(f"parallel sentences {len(sents)} -> test {len(test_s)}")

    df = add_neighbours(df_all)
    df = add_acc_features(df)
    df["sent"] = df["utt_id"].str.split("_", n=2).str[-1]

    tr = (~df.sent.isin(test_s)).to_numpy()
    te = df.sent.isin(test_s).to_numpy()
    train_s = set(df.loc[tr, "sent"].unique()) - test_s
    assert not (train_s & test_s)
    print(f"train sentences {len(train_s)} / test sentences {len(test_s)} "
          f"(overlap {len(train_s & test_s)})")
    print(f"rows: train {tr.sum()}  test {te.sum()}")

    vocab = build_vocab(df, tr)
    d = df[df.voiced & ~df.is_pause]
    trf = (d.sent.isin(train_s)).to_numpy()
    tef = (d.sent.isin(test_s)).to_numpy()
    Xf = np.column_stack([encode(d, vocab), d[NUMS].to_numpy(dtype="float32")])
    cat_mask = [True] * len(CAT_ALL) + [False] * len(NUMS)

    print("\ntraining HGB on unseen-sentence protocol ...")
    mf = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        categorical_features=cat_mask, early_stopping=True, validation_fraction=0.1,
        random_state=SEED)
    mf.fit(Xf[trf], d.f0_st.to_numpy()[trf])
    pred = mf.predict(Xf[tef])
    y = d.f0_st.to_numpy()[tef]
    mae = float(np.mean(np.abs(y - pred)))
    corr = float(np.corrcoef(y, pred)[0, 1])
    print(f"  per-phone: MAE {mae:.3f} st   corr {corr:.3f}")

    # baseline: per-phone training mean
    means = d[trf].groupby("phone").f0_st.mean()
    base = d[tef].phone.map(means).fillna(d[trf].f0_st.mean()).to_numpy()
    print(f"  baseline per-phone-mean: MAE {np.mean(np.abs(y - base)):.3f} st   "
          f"corr {np.corrcoef(y, base)[0, 1]:.3f}")

    # ---- the metric that matters: contour vs native median on held-out sentences ----
    tdb = np.load(os.path.join(DS, "jvs_sentence_std_100.npz"), allow_pickle=True)
    import jvs_prosody as jp
    tr_map = jp.transcripts()
    print("\n=== 未见句子的轮廓相关（vs 母语中位轮廓）===")
    idx = d[tef].copy()
    idx["pred"] = pred
    rs = []
    for s in sorted(test_s):
        uid_prefix = "parallel100_"
        # find utt ids belonging to this sentence
        sub = idx[idx.sent == s]
        if sub.empty:
            continue
        tmpl = None
        for u in tdb.files:
            if u.endswith(s):
                tmpl = tdb[u]
                break
        if tmpl is None:
            continue
        # average predicted per mora is unavailable without phone->mora map here;
        # compare per-phone only for a rough view, skipped
        rs.append((s, len(sub)))
    # proper contour comparison: predict for one speaker and compare to template
    import sentence_standard as SS
    from prosody_features import phones_from_text
    from train_prosody_with_acc import acc_per_phone
    spk = "jvs001"
    print(f"{'sentence':22} {'morae':>6} {'r(pred vs native median)':>26}")
    out = []
    for s in sorted(test_s):
        name = s
        text = None
        for k, v in tr_map.items():
            if k.endswith(name):
                text = v
                break
        if not text:
            continue
        tkey = next((u for u in tdb.files if u.endswith(name)), None)
        if tkey is None:
            continue
        tmpl = tdb[tkey]
        phones = phones_from_text(text)
        acc = acc_per_phone(text)
        prev_dur = float(d[trf].dur_ms.median())
        vals = []
        for i, p in enumerate(phones):
            feats = {"phone": p["phone"],
                     "prev_phone": phones[i - 1]["phone"] if i > 0 else "<s>",
                     "next_phone": phones[i + 1]["phone"] if i + 1 < len(phones) else "</s>",
                     "spk_id": spk,
                     "a_prev": p["a_prev"], "a_cur": p["a_cur"], "a_next": p["a_next"],
                     "f_mora": p["f_mora"], "f_ap": p["f_ap"], "j_pos": p["j_pos"],
                     "j_len": p["j_len"], "k_cur": p["k_cur"], "k_total": p["k_total"],
                     "k_phones": p["k_phones"], "pos_rel": p["pos_rel"],
                     "prev_dur": prev_dur,
                     "drop_pos": acc[i][0], "mora_level": acc[i][1],
                     "dist_to_drop": acc[i][2], "mora_idx_in_word": acc[i][3]}
            xc = np.array([[vocab[c].get(feats[c], 0) for c in CAT_ALL]], dtype="float32")
            xn = np.array([[feats[n] for n in NUMS]], dtype="float32")
            vals.append(float(mf.predict(np.column_stack([xc, xn]))[0]))
        vals = np.array(vals)
        # per-mora median (group like elsewhere)
        groups, cur = [], []
        for ph, v in zip([p["phone"] for p in phones], vals):
            if ph in ("sil", "pau", "sp"):
                continue
            cur.append(v)
            if ph in set("a i u e o I U".split()) | {"N", "cl"}:
                groups.append(np.median(cur))
                cur = []
        if cur:
            groups.append(np.median(cur))
        if len(groups) != len(tmpl):
            continue
        g = np.array(groups)
        ok = np.isfinite(tmpl)
        if ok.sum() < 5:
            continue
        r = float(np.corrcoef(g[ok], tmpl[ok])[0, 1])
        out.append(r)
        print(f"{name:22} {len(tmpl):6d} {r:+26.3f}")
    if out:
        out = np.array(out)
        print(f"\n  mean r = {out.mean():.3f}   p10 = {np.percentile(out,10):.3f}   "
              f"n = {len(out)}")
        print(f"  达标（>=0.85）: {'是' if out.mean() >= 0.85 else '否'}")
    json.dump({"mae": mae, "corr": corr,
               "contour_r_mean": float(np.mean(out)) if len(out) else None,
               "n_test_sentences": int(len(out))},
              open(os.path.join(DS, "sentence_split_result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
