#!/usr/bin/env python3
"""Root-cause the spurious ム: what did Whisper actually hear, and how did g2p turn it
into morae?"""
import glob
import json
import os
import sys

import pyopenjtalk

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from phase2_mora import detect, split_morae, kana_of, actual_morae  # noqa: E402

WORK = os.path.join(AC, "test_inbox", "out", "_work")
TEXT = "まえにすすんでください"

for p in sorted(glob.glob(os.path.join(WORK, "*asr*.json"))):
    print("=" * 78)
    print(os.path.basename(p))
    d = json.load(open(p, encoding="utf-8"))
    for k, v in d.items():
        print(f"  key={k!r}")
        print(f"  text={v.get('text')!r}")
        print("  words:")
        for w in v.get("words", []):
            kana = kana_of(w["word"])
            print(f"    {w['start']:.3f}-{w['end']:.3f}  {w['word']!r:16} "
                  f"g2p={kana!r:14} morae={split_morae(kana)}")

print()
print("=" * 78)
print("Full detect() trace for the staged file")
d = json.load(open(os.path.join(WORK, "前に進んでください_asr2.json"), encoding="utf-8"))
words = list(d.values())[0]["words"]
ops, errors, tgt, act = detect(TEXT, words)
print(f"target morae ({len(tgt)}): {tgt}")
print(f"actual morae ({len(act)}): {[a[0] for a in act]}")
print()
for o in ops:
    mark = "  " if o["tag"] == "equal" else "??"
    print(f"{mark} {o['tag']:9} tgt={o['tgt']} act={o['act']} tgt_idx={o['tgt_idx']} "
          f"act_idx={o['act_idx']}")
print()
print(f"errors: {len(errors)}")
for e in errors:
    print(f"  [{e['type']:8}] expected={e['expected']!r:6} heard={e['heard']!r:6} "
          f"mora_index={e['mora_index']} time={e['time']}")

print()
print("=" * 78)
print("Where does ム come from? g2p round-trip of each ASR word fragment")
for w in words:
    k = kana_of(w["word"])
    print(f"  {w['word']!r:20} -> {k!r:18} contains ム? {'ム' in k}")
