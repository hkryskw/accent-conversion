#!/usr/bin/env python3
"""Print the first N parallel100 ground-truth transcripts (shared by all JVS speakers)."""
import json

MANIFEST = "/mnt/d/自研模型/accent-conversion/clean_jvs/manifest.jsonl"

recs = []
with open(MANIFEST, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["spk_id"] == "jvs001" and r["subset"] == "parallel100":
            recs.append(r)
recs.sort(key=lambda r: r["utt_id"])
for i, r in enumerate(recs[:10], 1):
    print(f"{i:2d}\t{r['utt_id']}\t{r['text']}")
