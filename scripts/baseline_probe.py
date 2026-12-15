#!/usr/bin/env python3
"""Train/val splits + trivial baselines for the stage-1 targets.

The baselines matter: a 15-20M duration/F0 head is only worth training if it beats
"predict the speaker's mean" and "predict the phone-type mean" by a clear margin.
"""
import json
import os

import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def main():
    df = pd.read_parquet(os.path.join(DS, "pairs.parquet"))
    utts = np.array(sorted(df.utt_id.unique()))
    rng = np.random.default_rng(1234)
    rng.shuffle(utts)
    n_val = int(len(utts) * 0.1)
    val_utts = set(utts[:n_val])
    df["split"] = np.where(df.utt_id.isin(val_utts), "val", "train")

    # speaker hold-out (generalisation probe; all JVS speakers are seen in production)
    spks = np.array(sorted(df.spk_id.unique()))
    rng.shuffle(spks)
    held = set(spks[:10])
    df["split_speaker"] = np.where(df.spk_id.isin(held), "held_out", "train")

    df.to_parquet(os.path.join(DS, "pairs.parquet"), index=False, compression="zstd")

    tr = df[df.split == "train"]
    va = df[df.split == "val"]
    print(f"train: {tr.utt_id.nunique():,} utts / {len(tr):,} phones")
    print(f"val  : {va.utt_id.nunique():,} utts / {len(va):,} phones")
    print(f"held-out speakers: {sorted(held)}")

    # ---------------- duration baselines (all phones, ms)
    print("\n=== duration MAE (ms) on val ===")
    y = va.dur_ms.to_numpy()
    b1 = np.full_like(y, tr.dur_ms.mean())
    b2 = va.spk_id.map(tr.groupby("spk_id").dur_ms.mean()).fillna(tr.dur_ms.mean()).to_numpy()
    key = ["spk_id", "phone"]
    spk_phone = tr.groupby(key).dur_ms.mean()
    b3 = va.set_index(key).index.map(spk_phone).to_numpy(dtype=float)
    b3 = np.where(np.isnan(b3), b2, b3)
    for name, pred in (("global mean", b1), ("speaker mean", b2),
                       ("speaker x phone mean", b3)):
        print(f"  {name:22} MAE={mae(y, pred):7.2f}  RMSE={np.sqrt(np.mean((y-pred)**2)):7.2f}")

    # log-domain equivalent (what a model would regress)
    yl = va.log_dur.to_numpy()
    print("  (log domain) speaker x phone mean MAE =",
          round(mae(yl, np.log(np.clip(b3, 1, None))), 4))

    # ---------------- F0 baselines (voiced, semitone)
    print("\n=== f0_st MAE (semitones) on val (voiced only) ===")
    vv = va[va.voiced & ~va.is_pause]
    yv = vv.f0_st.to_numpy()
    c0 = np.zeros_like(yv)
    c1 = vv.spk_id.map(tr[tr.voiced].groupby("spk_id").f0_st.mean()).fillna(0).to_numpy()
    spk_phone_f0 = tr[tr.voiced & ~tr.is_pause].groupby(["spk_id", "phone"]).f0_st.mean()
    c2 = vv.set_index(["spk_id", "phone"]).index.map(spk_phone_f0).to_numpy(dtype=float)
    c2 = np.where(np.isnan(c2), c1, c2)
    for name, pred in (("speaker median (0)", c0), ("speaker mean", c1),
                       ("speaker x phone mean", c2)):
        print(f"  {name:22} MAE={mae(yv, pred):7.3f}  std={np.std(yv-pred):7.3f}")

    # ---------------- how much of the variance is speaker tempo?
    print("\n=== variance decomposition (log_dur) ===")
    tot = df.log_dur.var()
    within = df.groupby("spk_id").log_dur.var().mean()
    print(f"  total var={tot:.4f}  mean within-speaker var={within:.4f}  "
          f"-> speaker explains {1-within/tot:.1%}")
    totv = df[df.voiced & ~df.is_pause].f0_st.var()
    withinv = df[df.voiced & ~df.is_pause].groupby("spk_id").f0_st.var().mean()
    print(f"  f0_st: total var={totv:.4f} within-speaker={withinv:.4f} "
          f"-> speaker explains {1-withinv/totv:.1%}")

    splits = {
        "val_utterances": sorted(val_utts),
        "held_out_speakers": sorted(held),
        "seed": 1234,
    }
    with open(os.path.join(DS, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    print("\nsplits ->", os.path.join(DS, "splits.json"))


if __name__ == "__main__":
    main()
