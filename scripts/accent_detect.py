#!/usr/bin/env python3
"""Pitch-accent verdict: observed downstep position vs the standard accent.

The expected accent used to come from a hand-written 5-word table. That table was wrong
for いもうと (listed as heiban, actually nakadaka [3]) and it silently capped the tool at
five words. Expectations now come from OpenJTalk's dictionary via accent_nucleus, so any
word works and there is one single source of truth.

What this can and cannot see
----------------------------
The measurement is per-mora median F0 inside the word, then the largest adjacent-mora
drop. That is enough to place a *within-word* downstep, which discriminates:
    atamadaka (drop after 1)  vs  nakadaka (drop after k)
It is NOT enough to separate 平板 from 尾高: both stay high through the last mora and
differ only on the FOLLOWING particle. So `internal_drop()` collapses them to 0 and the
verdict is reported as "无内部下降" -- we do not claim to have tested the particle.
"""
import os
import sys

import numpy as np
import parselmouth
import pyopenjtalk
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_nucleus import words as accent_words  # noqa: E402
from align_phones import align  # noqa: E402

CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
INBOX = os.path.join(AC, "test_inbox")
VOWELS = set("a i u e o I U".split())
THRESH = 1.4        # semitones; below this we call it "no drop"

CASES = [
    ("橋.wav", "橋"), ("箸.wav", "箸"),
    ("kokoro_correct.wav", "こころ"), ("kokoro_error.wav", "こころ"),
    ("tamago_correct.wav", "たまご"), ("tamago_error.wav", "たまご"),
    ("imouto_correct.wav", "いもうと"), ("imouto_error.wav", "いもうと"),
]


def mora_f0(path, text):
    """Per-mora median F0 (Hz). NaN where a mora has too few voiced frames."""
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(path, text, CTC)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=350, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    groups, cur = [], []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        cur.append(s)
        if s["phone"] in VOWELS or s["phone"] in ("N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        a, b = g[0]["start"], g[-1]["end"]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        out.append(float(np.median(f0[m])) if m.sum() >= 2 else np.nan)
    return np.array(out)


def expected_of(word):
    """Kana for alignment + expected within-word drop, from the dictionary."""
    ws = accent_words(word)
    if not ws:
        return None
    rec = ws[0]
    return pyopenjtalk.g2p(word, kana=True), rec


def verdict(obs_pos, drop, exp_drop):
    if exp_drop == 0:
        ok = obs_pos == 0
        return ok, ("无内部下降" if ok else f"多了一个下降(第{obs_pos}拍后)")
    ok = obs_pos == exp_drop and drop <= -THRESH
    if ok:
        return True, "符合"
    if obs_pos == 0:
        return False, f"缺少下降(应在第{exp_drop}拍后)"
    return False, f"下降位置错(应在第{exp_drop}拍后, 实际第{obs_pos}拍后)"


def main():
    print(f"{'file':22} {'词':>5} {'标准':>16} {'实测':>12} {'降幅st':>7}  判定")
    ok = tot = 0
    for name, word in CASES:
        p = os.path.join(INBOX, name)
        if not os.path.exists(p):
            print(f"{name:22} {word:>5}  (missing)")
            continue
        exp = expected_of(word)
        if exp is None:
            print(f"{name:22} {word:>5}  (dictionary has no accent for this word)")
            continue
        text, rec = exp
        n_mora = rec["mora_n"]
        exp_drop = rec["internal_drop"]
        std_s = f"{rec['kind_ja']}{ '(' + str(rec['acc']) + ')' if rec['acc'] else ''}"
        if exp_drop == 0:
            std_s += " 无内部降"

        hz = mora_f0(p, text)
        hz = hz[~np.isnan(hz)]
        if len(hz) < 2:
            print(f"{name:22} {word:>5} {std_s:>16}  voiced morae too few ({len(hz)})")
            continue
        st = 12 * np.log2(hz / 100.0)
        d = np.diff(st)
        k = int(np.argmin(d))
        drop = float(d[k])
        obs_pos = k + 1 if drop <= -THRESH else 0
        obs_s = "无下降" if obs_pos == 0 else f"第{obs_pos}拍后降"
        good, why = verdict(obs_pos, drop, exp_drop)
        tot += 1
        ok += int(good)
        print(f"{name:22} {word:>5} {std_s:>16} {obs_s:>12} {drop:+7.2f}  "
              f"{'OK' if good else why}")

    print(f"\n符合标准 {ok}/{tot}")
    print("注：平板与尾高在单词内部都无下降，二者区别落在后续助词上，本检测不判定助词。")
    return 0 if ok == tot else 1


if __name__ == "__main__":
    sys.exit(main())
