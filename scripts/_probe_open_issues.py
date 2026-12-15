#!/usr/bin/env python3
"""Two loose ends.

A. Does the dictionary really distinguish いもうと from おとうと, or is acc=3 a bug?
B. The two モーラ时长 flags (e 2.02x, i 1.65x) -- are they outliers or normal spread?
   Print the FULL per-mora table rather than only the flagged rows.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_nucleus import describe  # noqa: E402

print("=" * 78)
print("A. dictionary accent for 4-mora family words")
print("=" * 78)
for w in ("おとうと", "いもうと", "おかあさん", "おとうさん", "ともだち",
          "ありがとう", "にほんご", "だいがく", "せんせい", "がくせい"):
    print(f"  {w:10} {describe(w)}")

print()
print("=" * 78)
print("B. full per-mora duration table for まえにすすんでください")
print("=" * 78)
from align_phones import align            # noqa: E402
from mora_check_strict import mora_groups, trim_onset, PAUSE  # noqa: E402
from p5_edit import expected_ms           # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

WAV = os.path.join(AC, "test_inbox", "out", "_work", "前に進んでください_raw.wav")
TEXT = "まえにすすんでください"
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")

y, sr = sf.read(WAV, dtype="float32")
spans, score = align(WAV, TEXT, CTC)
exp = expected_ms(TEXT)
all_phones = [q["phone"] for q in phones_from_text(TEXT)]
pairs = [(ph, v) for ph, v in zip(all_phones, exp) if ph not in PAUSE]
groups = mora_groups(spans)

print(f"  ctc score={score:.2f}  phones={len(all_phones)}  pairs={len(pairs)}  "
      f"groups={len(groups)}")
rows, idx = [], 0
for gi, g in enumerate(groups):
    n = len(g)
    chunk = pairs[idx: idx + n]
    e = sum(c[1] for c in chunk)
    start = g[0]["start"]
    if gi == 0:
        start = trim_onset(y, sr, start, g[-1]["end"])
    d = (g[-1]["end"] - start) * 1000
    idx += n
    rows.append((gi, [s["phone"] for s in g], round(d), round(e), d / e if e else np.nan))

med = float(np.median([r[4] for r in rows]))
print(f"  median ratio = {med:.3f}")
print(f"  {'#':>3} {'phones':16} {'meas':>6} {'exp':>6} {'ratio':>7} {'rel':>6}")
for gi, ph, d, e, r in rows:
    print(f"  {gi:3d} {str(ph):16} {d:6d} {e:6d} {r:7.3f} {r/med:6.3f}")

rs = np.array([r[4] for r in rows])
print(f"\n  raw ratio  : min {rs.min():.2f}  med {np.median(rs):.2f}  max {rs.max():.2f}  "
       f"std {rs.std():.2f}")
rel = rs / med
print(f"  after med  : min {rel.min():.2f}  med {np.median(rel):.2f}  max {rel.max():.2f}")
print(f"  flagged at 1.6 : {[r[1] for r in rows if r[4]/med > 1.6]}")
print(f"  flagged at 2.0 : {[r[1] for r in rows if r[4]/med > 2.0]}")
print(f"  flagged at 2.2 : {[r[1] for r in rows if r[4]/med > 2.2]}")
