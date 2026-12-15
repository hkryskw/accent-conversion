#!/usr/bin/env python3
"""Export the generated target and a before/after/target contour plot for the long take."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

PARTS = [
    "既に精神を提出していて、今日は追加書類をお持ちの方は、番号蓋を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
BEFORE = "samples/long1/long13.wav"
AFTER = "samples/long1/long13_onepass.wav"

full = "".join(PARTS)
target = np.concatenate([predict_sentence_contour(t) for t in PARTS])
target = target - np.nanmedian(target)

prep = jp.prepare_learner_audio(BEFORE)
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
b = jp.mora_f0_st(prep, groups)
prep2 = jp.prepare_learner_audio(AFTER)
a = jp.mora_f0_st(prep2, groups)

n = min(len(target), len(b), len(a))
b = b[:n] - np.nanmedian(b[:n])
a = a[:n] - np.nanmedian(a[:n])

import csv
csvp = "samples/long1/target_contour.csv"
with open(csvp, "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["mora", "target_rel_st", "before_rel_st", "after_rel_st"])
    for i in range(n):
        w.writerow([i + 1, round(float(target[i]), 3),
                    "" if not np.isfinite(b[i]) else round(float(b[i]), 3),
                    "" if not np.isfinite(a[i]) else round(float(a[i]), 3)])
print(f"  -> {csvp}  ({n} morae)")

fig, ax = plt.subplots(1, 1, figsize=(16, 5))
x = np.arange(1, n + 1)
ax.plot(x, target[:n], "s-", ms=3, lw=1.0, color="tab:red", label="target (BiGRU prediction)")
ax.plot(x, b, "o-", ms=2, lw=0.8, color="tab:blue", alpha=0.7, label="before")
ax.plot(x, a, "o-", ms=2, lw=0.8, color="tab:green", label="after")
ax.axvline(72 + 0.5, color="k", ls="--", lw=0.8)
ax.text(73, ax.get_ylim()[1] * 0.9, "sentence boundary", fontsize=8)
ax.set_xlabel("mora index")
ax.set_ylabel("relative pitch (st)")
ax.set_title("long13: target vs before vs after  (r: 0.057 -> 0.892)")
ax.legend(fontsize=8)
fig.tight_layout()
p = "samples/long1/target_vs_result.png"
fig.savefig(p, dpi=110)
plt.close(fig)
print(f"  -> {p}")
