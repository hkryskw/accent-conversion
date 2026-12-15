#!/usr/bin/env python3
"""Audit + plot for the corrected-text one-pass repair."""
import csv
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
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
BEFORE = "samples/long1/long13.wav"
AFTER = "samples/long1/long13_v2.wav"
full = "".join(PARTS)
target = np.concatenate([predict_sentence_contour(t) for t in PARTS])
target = target - np.nanmedian(target)

prep = jp.prepare_learner_audio(BEFORE)
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
b = jp.mora_f0_st(prep, groups)
a = jp.mora_f0_st(jp.prepare_learner_audio(AFTER), groups)
n = min(len(target), len(b), len(a))
b = b[:n] - np.nanmedian(b[:n])
a = a[:n] - np.nanmedian(a[:n])
tg = target[:n]

err = np.abs(a - tg)
ok = np.isfinite(err)
print(f"  morae {n}  finite {ok.sum()}")
print(f"  median |after-target| = {np.median(err[ok]):.2f} st   p90 "
      f"{np.percentile(err[ok],90):.2f}   max {np.nanmax(err):.2f}")
print(f"  mora 98: before {b[97]:+.2f}  target {tg[97]:+.2f}  after {a[97]:+.2f}")


def r_of(v, t):
    m = np.isfinite(v[:len(t)]) & np.isfinite(t)
    return float(np.corrcoef(v[:len(t)][m], t[m])[0, 1]) if m.sum() > 2 else float("nan")


print(f"  r(before,target) = {r_of(b, tg):+.3f}   r(after,target) = {r_of(a, tg):+.3f}")
print(f"  r(unused) {r_of(a, tg):+.3f}")

csvp = "samples/long1/target_contour_v2.csv"
with open(csvp, "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["mora", "target_rel_st", "before_rel_st", "after_rel_st"])
    for i in range(n):
        w.writerow([i + 1, round(float(tg[i]), 3),
                    "" if not np.isfinite(b[i]) else round(float(b[i]), 3),
                    "" if not np.isfinite(a[i]) else round(float(a[i]), 3)])

fig, ax = plt.subplots(1, 1, figsize=(16, 5))
x = np.arange(1, n + 1)
ax.plot(x, tg, "s-", ms=3, lw=1.0, color="tab:red", label="target (BiGRU, corrected text)")
ax.plot(x, b, "o-", ms=2, lw=0.8, color="tab:blue", alpha=0.7, label="before")
ax.plot(x, a, "o-", ms=2, lw=0.8, color="tab:green", label="after")
ax.axvline(72 + 0.5, color="k", ls="--", lw=0.8)
ax.text(73, ax.get_ylim()[1] * 0.92, "sentence boundary", fontsize=8)
ax.set_xlabel("mora index")
ax.set_ylabel("relative pitch (st)")
ax.set_title("long13 (corrected text): target vs before vs after  "
             f"(r {r_of(b, tg):+.3f} -> {r_of(a, tg):+.3f})")
ax.legend(fontsize=8)
fig.tight_layout()
p = "samples/long1/target_vs_result_v2.png"
fig.savefig(p, dpi=110)
plt.close(fig)
print(f"  -> {csvp}\n  -> {p}")
