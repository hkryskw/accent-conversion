#!/usr/bin/env python3
"""Verify the acc feature aligns 1:1 with the parquet phone sequence before training.

A silent misalignment here would train the model on garbage and look plausible.
Compares, for several utterances across subsets, the parquet phone column against the
phone sequence derived from extract_fullcontext, and prints the acc features.
"""
import os
import sys

import pandas as pd
import pyopenjtalk

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_prosody_with_acc import acc_per_phone, transcripts_for  # noqa: E402

df = pd.read_parquet(os.path.join(DS, "pairs.parquet"),
                     columns=["utt_id", "spk_id", "subset", "idx", "phone"])
keys = df[["utt_id", "spk_id", "subset"]].drop_duplicates()
# pick a few different subsets
sample = pd.concat([keys[keys.subset == s].head(2) for s in
                    keys.subset.unique()]).head(8)

ok = bad = 0
for _, r in sample.iterrows():
    name = r.utt_id.split("_", 2)[-1]
    text = transcripts_for(r.spk_id, r.subset).get(name)
    if not text:
        print(f"{r.utt_id}: no text")
        continue
    phones_fc = [lb.split("/")[0].split("+")[0].split("-")[-1]
                 for lb in pyopenjtalk.extract_fullcontext(text)]
    pq = df[df.utt_id == r.utt_id].sort_values("idx").phone.tolist()
    match = phones_fc == pq
    accs = acc_per_phone(text)
    if match:
        ok += 1
    else:
        bad += 1
    print(f"{r.utt_id:46} phones={len(pq):3d} fc={len(phones_fc):3d} "
          f"{'MATCH' if match else 'MISMATCH'}  acc_len={len(accs)}")
    if not match:
        for i, (a, b) in enumerate(zip(pq, phones_fc)):
            if a != b:
                print(f"    first diff at idx {i}: parquet={a!r} fc={b!r}")
                break
    else:
        print(f"    first 12 acc features: {accs[:12]}")

print(f"\nmatched {ok} / {ok+bad}")
