#!/usr/bin/env python3
"""Re-measure every repair with a metric that cannot cheat.

sentence_repair reports r_after by RE-ALIGNING the output. That gives the aligner freedom to
move mora boundaries, and on take1 the same file measures 0.546 (original boundaries) versus
0.827 (re-aligned) -- a 0.28 spread. Any number produced that way is unreliable, including
the ones already reported for 003_take1 and take2.

This script measures the honest way: the output has the same duration as the input whenever
no tempo change was applied, so the ORIGINAL alignment boundaries still apply and must be
used for both.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

CASES = [
    ("003_take1 (JVS template)", "samples/VOICEACTRESS100_003_standard_take1.wav",
     "samples/_spike_test.wav", "VOICEACTRESS100_003", None),
    ("colleague take1", "samples/colleague/test-test.wav",
     "samples/colleague_final/take1_fixed.wav", None, "すみません こんにちは"),
    ("colleague take1 full-WORLD", "samples/colleague/test-test.wav",
     "samples/colleague/test-test_fixed.wav", None, "すみません こんにちは"),
    ("colleague take2", "samples/colleague2/take2.wav",
     "samples/colleague_final/take2_fixed.wav", None, "インターネット"),
    ("colleague take2 full-WORLD", "samples/colleague2/take2.wav",
     "samples/colleague2/take2_fixed.wav", None, "インターネット"),
]


def target_contour(utt, text):
    if utt:
        db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std_100.npz"),
                     allow_pickle=True)
        return db[utt]
    from seq_contour_predictor import predict_sentence_contour
    return predict_sentence_contour(text)


def contour_with_fixed_boundaries(wav, text):
    prep = jp.prepare_learner_audio(wav)
    spans, _ = SR.align(prep, text, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    return jp.mora_f0_st(prep, groups), groups, prep


print(f"  {'case':30} {'r_before':>9} {'r_after':>9} {'delta':>7}  morae")
for name, before, after, utt, text in CASES:
    if not (os.path.exists(before) and os.path.exists(after)):
        print(f"  {name:30} MISSING")
        continue
    if utt:
        text = jp.transcripts()[utt]
    tgt = target_contour(utt, text)
    b, groups, prep = contour_with_fixed_boundaries(before, text)
    # same boundaries applied to the output
    prep2 = jp.prepare_learner_audio(after)
    a = jp.mora_f0_st(prep2, groups)

    def r_of(v):
        n = min(len(v), len(tgt))
        ok = np.isfinite(v[:n])
        if ok.sum() < 3:
            return float("nan")
        x = np.asarray(v[:n])[ok]
        y = tgt[:n][ok]
        return float(np.corrcoef(x - x.mean(), y - y.mean())[0, 1])

    rb, ra = r_of(b), r_of(a)
    print(f"  {name:30} {rb:+9.3f} {ra:+9.3f} {ra-rb:+7.3f}  {len(groups)}")
