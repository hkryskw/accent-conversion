#!/usr/bin/env python3
"""Print the native target contour for a sentence, so a take can be aimed deliberately."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

UTT = sys.argv[1] if len(sys.argv) > 1 else "VOICEACTRESS100_003"

db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"), allow_pickle=True)
if UTT not in db.files:
    print(f"{UTT} not in DB: {db.files}")
    sys.exit(1)
tmpl = db[UTT]
text = jp.transcripts()[UTT]

# mora labels
from prosody_features import phones_from_text
phones = [p["phone"] for p in phones_from_text(text)]
morae, cur = [], []
for ph in phones:
    if ph in jp.PAUSE:
        continue
    cur.append(ph)
    if ph in jp.MORAFINAL:
        morae.append("".join(cur))
        cur = []
if cur:
    morae.append("".join(cur))

d = np.diff(tmpl)
downs = [i + 1 for i, x in enumerate(d) if x <= -4.0]
print(f"{UTT}\n{text}\n")
print(f"{len(tmpl)} morae, downsteps after morae {downs}\n")
print(f"{'#':>3} {'mora':7} {'st':>7}  bar")
for i, (m, v) in enumerate(zip(morae, tmpl)):
    n = int(round((v - tmpl.min()) / max(tmpl.max() - tmpl.min(), 1e-6) * 40))
    mark = "  <== 降点" if (i + 1) in downs else ""
    print(f"{i+1:3d} {m:7} {v:+7.2f}  {'#'*n}{mark}")
