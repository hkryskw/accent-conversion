#!/usr/bin/env python3
"""Check for SENTENCE leakage in the prosody model's train/val split.

If `split` is random over rows/utterances without grouping by the sentence text, then the
same sentence appears in both train and val (with different speakers). A model can then
memorise each sentence's average contour instead of learning what the accent symbols imply:
validation MAE looks healthy (1.7 st) while minimal pairs stay indistinguishable -- exactly
the symptom we measured.

The honest protocol for "learn the standard from 100 speakers" is to split by SENTENCE, so
the test set contains sentences never seen in training.
"""
import os

import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")

df = pd.read_parquet(os.path.join(DS, "pairs.parquet"),
                     columns=["utt_id", "spk_id", "subset", "split", "split_speaker"])
df["sent"] = df["utt_id"].str.split("_", n=2).str[-1]
df["utt_level"] = df["utt_id"]

print(f"rows {len(df)}  utterances {df.utt_id.nunique()}  sentences {df.sent.nunique()}")
print("\nsplit counts (rows):")
print(df.split.value_counts().to_string())
print("\nsplit_speaker counts (rows):")
print(df.split_speaker.value_counts().to_string())

for split_col in ("split", "split_speaker"):
    tr = set(df.loc[df[split_col] == "train", "sent"].unique())
    va = set(df.loc[df[split_col] == "val", "sent"].unique())
    both = tr & va
    print(f"\n=== by {split_col} ===")
    print(f"  sentences in train : {len(tr)}")
    print(f"  sentences in val   : {len(va)}")
    print(f"  sentences in BOTH  : {len(both)}"
          f"   {'<-- LEAKAGE' if both else '<-- clean'}")

# per-speaker view: for parallel100, are the same utt ids in both splits?
p = df[df.subset == "parallel100"]
tr_u = set(p.loc[p["split"] == "train", "utt_id"].unique())
va_u = set(p.loc[p["split"] == "val", "utt_id"].unique())
print("\nparallel100 utterance ids:")
print(f"  train {len(tr_u)}  val {len(va_u)}  overlap {len(tr_u & va_u)}")
