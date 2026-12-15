#!/usr/bin/env python3
"""Why did the corrected text make r_after drop from 0.892 to 0.519?

The wrong text (精神/番号蓋) gave 0.892; the right text (申請/番号札) gives 0.519. Both have
106 morae, so the difference is not length. Audit per mora: where does the output miss the
target, and is the miss concentrated (a few bad morae) or uniform (the correction is just
weaker everywhere)?
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
BEFORE = "samples/long1/long13.wav"
AFTER = "samples/long1/long13_fixed_text.wav"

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
br = b[:n] - np.nanmedian(b[:n])
ar = a[:n] - np.nanmedian(a[:n])
tg = target[:n]

err = np.abs(ar - tg)
ok = np.isfinite(err)
print(f"  morae {n}  finite {ok.sum()}")
print(f"  median |after-target| = {np.median(err[ok]):.2f} st   "
      f"p90 {np.percentile(err[ok], 90):.2f}   max {np.nanmax(err):.2f}")

def r_of(v, t):
    m = np.isfinite(v[:len(t)]) & np.isfinite(t)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(v[:len(t)][m], t[m])[0, 1])

print(f"  r(before, target) = {r_of(br, tg):+.3f}")
print(f"  r(after , target) = {r_of(ar, tg):+.3f}")

print("\n  最差的 10 拍（after vs target）:")
order = np.argsort(-np.nan_to_num(err, nan=-1))[:10]
for i in order:
    print(f"    mora {i+1:3d}: before {br[i]:+6.2f}  target {tg[i]:+6.2f}  "
          f"after {ar[i]:+6.2f}  err {err[i]:5.2f}")

# how much of the correction was actually realised?
real = np.nanmedian(ar - br)
want = np.nanmedian(tg - br)
print(f"\n  median applied correction {real:+.2f} st vs intended {want:+.2f} st")
print(f"  realised / intended = {real/want*100 if want else float('nan'):.0f}%")
