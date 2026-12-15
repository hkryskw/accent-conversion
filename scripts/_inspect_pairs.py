#!/usr/bin/env python3
"""Inspect pairs.parquet so the acc feature can be joined correctly."""
import os
import sys

import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
df = pd.read_parquet(os.path.join(DS, "pairs.parquet"))
print("shape:", df.shape)
print("columns:", list(df.columns))
print("\ndtypes:")
print(df.dtypes)
print("\nhead:")
print(df.head(8).to_string())
print("\nsplit counts:")
print(df.split.value_counts())
print("\nn unique utt_id:", df.utt_id.nunique())
print("sample utt_ids:", df.utt_id.unique()[:8].tolist())
print("\nn unique spk_id:", df.spk_id.nunique())

# is there any text column?
txt_cols = [c for c in df.columns if "text" in c.lower() or "kana" in c.lower()]
print("\ntext-ish columns:", txt_cols)

# how many rows per utterance, and does idx start at 0
g = df[df.utt_id == df.utt_id.iloc[0]]
print(f"\nrows for {df.utt_id.iloc[0]}: {len(g)}  idx range {g.idx.min()}-{g.idx.max()}")
print(g[["idx", "phone", "dur_ms", "f0_st", "voiced", "is_pause"]].head(12).to_string())
