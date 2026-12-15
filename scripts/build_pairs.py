#!/usr/bin/env python3
"""Assemble the stage-1 training table from the extracted phone-level parquets.

Adds the normalised targets a speaker-conditioned Duration & F0 predictor needs:
  log_dur   = log(dur_ms)
  dur_rel   = dur_ms / speaker mean phone duration      (tempo-independent rhythm)
  f0_st     = 12*log2(f0_hz / speaker median F0)        (pitch-independent intonation)
  voiced    = f0_hz > 0

Writes dataset/pairs.parquet (one row per phone) and prints a sanity report.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")


def main():
    files = sorted(glob.glob(os.path.join(DS, "phones", "*.parquet")))
    if not files:
        raise SystemExit("no per-speaker parquet found")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))
    print(f"raw rows={len(df):,}  speakers={df.spk_id.nunique()}  utts={df.utt_id.nunique():,}")

    df = df.merge(spk[["spk_id", "median_f0", "mean_phone_ms", "phones_per_sec"]],
                  on="spk_id", how="left")

    df["log_dur"] = np.log(df["dur_ms"].clip(lower=1))
    df["dur_rel"] = df["dur_ms"] / df["mean_phone_ms"]
    df["voiced"] = df["f0_hz"] > 0
    df["f0_st"] = np.where(df["voiced"],
                           12 * np.log2(df["f0_hz"].clip(lower=1) / df["median_f0"]),
                           0.0)
    df["is_pause"] = df["phone"].isin(["sil", "pau"])
    df["pos_rel"] = df["idx"] / df.groupby("utt_id")["idx"].transform("max").clip(lower=1)

    out = os.path.join(DS, "pairs.parquet")
    df.to_parquet(out, index=False, compression="zstd")
    print(f"wrote {out}  ({os.path.getsize(out)/1e6:.1f} MB)")

    # ---------------- sanity report
    print("\n=== coverage ===")
    print(f"utterances      : {df.utt_id.nunique():,}")
    print(f"speakers        : {df.spk_id.nunique()}")
    print(f"phones          : {len(df):,}")
    print(f"voiced phone rate: {df.voiced.mean():.3f}")
    print(f"pause rate      : {df.is_pause.mean():.3f}")

    print("\n=== by gender ===")
    g = df[~df.is_pause].groupby("gender").agg(
        utts=("utt_id", "nunique"), phones=("phone", "size"),
        dur_ms=("dur_ms", "median"), voiced=("voiced", "mean"),
        f0_st_std=("f0_st", "std"))
    print(g.to_string())

    print("\n=== target sanity (voiced, non-pause) ===")
    sub = df[df.voiced & ~df.is_pause]
    print(f"f0_st  mean={sub.f0_st.mean():+.3f} std={sub.f0_st.std():.3f} "
          f"p1={sub.f0_st.quantile(0.01):+.2f} p99={sub.f0_st.quantile(0.99):+.2f}")
    print(f"log_dur mean={df.log_dur.mean():.3f} std={df.log_dur.std():.3f}")
    print(f"dur_ms  median={df.dur_ms.median():.1f} "
          f"p1={df.dur_ms.quantile(0.01):.1f} p99={df.dur_ms.quantile(0.99):.1f}")

    print("\n=== top phone inventory ===")
    print(df.phone.value_counts().head(12).to_string())

    print("\n=== per-speaker tempo spread ===")
    s = spk.sort_values("phones_per_sec")
    print(f"slowest: {s.iloc[0].spk_id} {s.iloc[0].phones_per_sec:.2f} phones/s")
    print(f"fastest: {s.iloc[-1].spk_id} {s.iloc[-1].phones_per_sec:.2f} phones/s")
    print(f"Tempo range {s.phones_per_sec.min():.2f}-{s.phones_per_sec.max():.2f} "
          f"({s.phones_per_sec.max()/s.phones_per_sec.min():.2f}x)")

    meta = {
        "n_rows": int(len(df)),
        "n_utts": int(df.utt_id.nunique()),
        "n_speakers": int(df.spk_id.nunique()),
        "speakers_with_labels": sorted(df.spk_id.unique().tolist()),
        "excluded_no_labels": ["jvs006", "jvs028"],
        "excluded_missing_audio": ["jvs030", "jvs074", "jvs089"],
        "columns": df.columns.tolist(),
    }
    with open(os.path.join(DS, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\nmeta ->", os.path.join(DS, "dataset_meta.json"))


if __name__ == "__main__":
    main()
