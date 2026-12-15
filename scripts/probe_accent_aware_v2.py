#!/usr/bin/env python3
"""Acceptance for the acc-retrained model: does it now SEPARATE minimal pairs?

Aggregate MAE barely moved (1.716 -> 1.710 st) because accent only affects a subset of
phones. The question that matters is whether the predicted F0 for 橋 (odaka) differs from
箸 (atamadaka) by more than the model's own error. Baseline was 1.04 st vs 1.72 st error.

Compares old model (dataset/prosody_model) and new (dataset/prosody_model_acc) side by side.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
sys.path.insert(0, os.path.join(AC, "scripts"))
from prosody_features import phones_from_text  # noqa: E402
from train_prosody_with_acc import acc_per_phone  # noqa: E402

OLD = os.path.join(DS, "prosody_model")
NEW = os.path.join(DS, "prosody_model_acc")
SPK = "jvs001"


def load(model_dir):
    meta = json.load(open(os.path.join(model_dir, "meta.json"), encoding="utf-8"))
    vocab = json.load(open(os.path.join(model_dir, "vocab.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(model_dir, "dur.joblib"))
    f0 = joblib.load(os.path.join(model_dir, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))
    return meta, vocab, dur, f0, spk


def predict(word, m):
    meta, vocab, dur, f0m, spk = m
    phones = phones_from_text(word)
    acc = acc_per_phone(word)
    srow = spk[spk.spk_id == SPK].iloc[0]
    prev_dur = float(srow.mean_phone_ms)
    out = []
    for i, p in enumerate(phones):
        feats = {
            "phone": p["phone"],
            "prev_phone": phones[i - 1]["phone"] if i > 0 else "<s>",
            "next_phone": phones[i + 1]["phone"] if i + 1 < len(phones) else "</s>",
            "spk_id": SPK,
            "a_prev": p["a_prev"], "a_cur": p["a_cur"], "a_next": p["a_next"],
            "f_mora": p["f_mora"], "f_ap": p["f_ap"],
            "j_pos": p["j_pos"], "j_len": p["j_len"],
            "k_cur": p["k_cur"], "k_total": p["k_total"], "k_phones": p["k_phones"],
            "pos_rel": p["pos_rel"], "prev_dur": prev_dur,
            "is_pause": 1.0 if p["is_pause"] else 0.0,
            "acc_word": acc[i][0] if i < len(acc) else 0,
            "mora_idx_in_word": acc[i][3] if i < len(acc) else 0,
            "acc_rel": acc[i][2] if i < len(acc) else 0,
            "drop_pos": acc[i][0] if i < len(acc) else 0,
            "mora_level": acc[i][1] if i < len(acc) else 0,
            "dist_to_drop": acc[i][2] if i < len(acc) else 0,
        }
        xc = np.array([[vocab[c].get(feats[c], 0) for c in meta["cats"]]], dtype="float32")
        xn = np.array([[feats[n] for n in meta["nums"]]], dtype="float32")
        d = float(np.exp(dur.predict(np.column_stack([xc, xn]))[0]))
        fn = np.array([[feats[n] for n in meta["nums_f0"]]], dtype="float32")
        st = float(f0m.predict(np.column_stack([xc, fn]))[0])
        out.append({"phone": p["phone"], "f0_st": st, "dur": d, "acc": feats["acc_rel"]})
        prev_dur = d
    return out


PAIRS = [("橋", "箸", "odaka[2] vs atamadaka[1]"),
         ("雨", "飴", "atamadaka[1] vs heiban[0]"),
         ("花", "鼻", "odaka[2] vs heiban[0] (词内相同, 应无差异)")]

for label, mdir in (("baseline (no acc)", OLD), ("new (with acc)", NEW)):
    try:
        m = load(mdir)
    except Exception as e:
        print(f"{label}: cannot load ({e})")
        continue
    mae = m[0].get("f0_val_mae_st", float("nan"))
    print("=" * 78)
    print(f"{label}   自报 F0 MAE = {mae} st")
    print("=" * 78)
    for a, b, note in PAIRS:
        pa, pb = predict(a, m), predict(b, m)
        n = min(len(pa), len(pb))
        da = [round(pa[i]["f0_st"], 3) for i in range(n)]
        db = [round(pb[i]["f0_st"], 3) for i in range(n)]
        diff = [abs(x - y) for x, y in zip(da, db)]
        mx = max(diff) if diff else float("nan")
        which = int(np.argmax(diff)) if diff else -1
        print(f"\n  {a} vs {b}   ({note})")
        print(f"    {a}: {' '.join(f'{x:+.2f}' for x in da)}")
        print(f"    {b}: {' '.join(f'{x:+.2f}' for x in db)}")
        print(f"    最大差 {mx:.3f} st @ idx {which}   "
              f"{'超过' if mx > mae else '未超过'}自身误差({mae} st)")
    print()
