#!/usr/bin/env python3
"""Why did imposing the predicted standard make the colleague's take worse?

The prediction claims a downstep after mora 4. Check that against the dictionary, which is
authoritative for word accent (9/9 on minimal pairs), and print all three contours so the
error is visible instead of inferred.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import accent_nucleus as an  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import contour_downsteps, predict_sentence_contour  # noqa: E402

WAV = os.path.join(AC, "samples", "colleague", "test-test.wav")
TEXT = "すみません こんにちは"

print("=== 词典重音（权威）===")
for ln in an.describe(TEXT):
    print("  " + ln)
print(f"  accent_nucleus.words: "
      f"{[(r['surface'], r['acc'], r['mora_n'], r['internal_drop'], r['kind_ja']) for r in an.words(TEXT)]}")

pred = predict_sentence_contour(TEXT)
print(f"\n=== BiGRU 预测轮廓（{len(pred)} 拍）===")
print("  " + " ".join(f"{v:+.2f}" for v in pred))
print(f"  预测降点: {contour_downsteps(pred)}")

print("\n=== 学习者实测轮廓（逐拍）===")
prep = jp.prepare_learner_audio(WAV)
spans, score = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
learner = jp.mora_f0_st(prep, groups)
print(f"  对齐 {len(groups)} 拍, score {score:.2f}")
print("  " + " ".join("  nan" if not np.isfinite(v) else f"{v:+.2f}" for v in learner))

n = min(len(pred), len(learner))
ok = np.isfinite(learner[:n])
a = np.asarray(learner[:n])[ok]
b = pred[:ok.sum()][:len(a)] if ok.sum() <= len(pred) else pred[ok][:len(a)]
print(f"\n  r(learner, pred)   = {np.corrcoef(a - a.mean(), pred[ok] - pred[ok].mean())[0,1]:+.3f}")
print(f"  学习者逐拍差分   : " + " ".join(f"{d:+.2f}" for d in np.diff(learner[:n])[np.isfinite(np.diff(learner[:n]))]))
print(f"  预测逐拍差分     : " + " ".join(f"{d:+.2f}" for d in np.diff(pred)))
