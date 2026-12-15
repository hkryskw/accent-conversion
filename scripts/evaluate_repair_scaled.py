#!/usr/bin/env python3
"""Measure repair effect without giving the aligner any freedom.

Two mistakes to avoid, both of which I made:
  * re-aligning the OUTPUT lets the aligner move boundaries; the same take1 file measured
    0.546 with original boundaries and 0.827 re-aligned (a 0.28 spread).
  * applying the ORIGINAL boundaries to a tempo-changed output is also wrong. 003_take1 was
    rendered with --tempo-native, shrinking 7.745 s to 6.892 s; comparing 7.745 s boundaries
    against 6.892 s audio is an 11% misalignment, which is what produced the alarming
    "-0.205" claim in FINDINGS 28.

Correct method: scale the original boundaries by the actual duration ratio (atempo is a
global uniform stretch), then measure. No re-alignment, no misalignment.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

CASES = [
    ("003_take1 (tempo applied)", "samples/VOICEACTRESS100_003_standard_take1.wav",
     "samples/_spike_test.wav", "VOICEACTRESS100_003", None),
    ("003_take1 (no tempo)", "samples/VOICEACTRESS100_003_standard_take1.wav",
     "samples/take3_fix_nospeed.wav", "VOICEACTRESS100_003", None),
    ("colleague take1 partial", "samples/colleague/test-test.wav",
     "samples/colleague_final/take1_fixed.wav", None, "すみません こんにちは"),
    ("colleague take1 full", "samples/colleague/test-test.wav",
     "samples/colleague/test-test_fixed.wav", None, "すみません こんにちは"),
    ("colleague take2 partial", "samples/colleague2/take2.wav",
     "samples/colleague_final/take2_fixed.wav", None, "インターネット"),
    ("colleague take2 full", "samples/colleague2/take2.wav",
     "samples/colleague2/take2_fixed.wav", None, "インターネット"),
]


def target_contour(utt, text):
    if utt:
        db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std_100.npz"),
                     allow_pickle=True)
        return db[utt]
    from seq_contour_predictor import predict_sentence_contour
    return predict_sentence_contour(text)


def r_of(v, tgt):
    n = min(len(v), len(tgt))
    ok = np.isfinite(v[:n]) & np.isfinite(tgt[:n])
    if ok.sum() < 3:
        return float("nan")
    x = np.asarray(v[:n])[ok]
    y = tgt[:n][ok]
    return float(np.corrcoef(x - x.mean(), y - y.mean())[0, 1])


print(f"  {'case':28} {'scale':>6} {'r_before':>9} {'r_after':>9} {'delta':>7}")
rows = []
for name, before, after, utt, text in CASES:
    if not (os.path.exists(before) and os.path.exists(after)):
        print(f"  {name:28} MISSING")
        continue
    if utt:
        text = jp.transcripts()[utt]
    tgt = target_contour(utt, text)

    prep = jp.prepare_learner_audio(before)
    spans, _ = SR.align(prep, text, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    b = jp.mora_f0_st(prep, groups)

    dur_b = sf.info(before).duration
    dur_a = sf.info(after).duration
    scale = dur_a / dur_b
    gs = [[(a * scale, bb * scale, ph) for (a, bb, ph) in g] for g in groups]

    prep2 = jp.prepare_learner_audio(after)
    a2 = jp.mora_f0_st(prep2, gs)

    rb, ra = r_of(b, tgt), r_of(a2, tgt)
    rows.append((name, scale, rb, ra, ra - rb))
    print(f"  {name:28} {scale:6.3f} {rb:+9.3f} {ra:+9.3f} {ra-rb:+7.3f}")

print("\n  说明：scale=1 表示未变速，边界直接沿用；scale≠1 时按比例缩放边界（无重对齐）。")
