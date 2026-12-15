#!/usr/bin/env python3
"""③ mora defects judged against a TRAINED duration model (per phoneme type), not a
per-utterance median.

The model is the HGB prosody predictor already trained on JVS (dur.joblib, MAE 18.8 ms),
conditioned on the phoneme and the target speaker. Statistics from JVS are printed so the
per-type baselines are visible.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402
from p5_edit import expected_ms  # noqa: E402

VOWELS = set("a i u e o I U".split())
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
TARGET_SPK = "jvs001"


def group_morae(spans):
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
    return groups


def main():
    df = pd.read_parquet(os.path.join(AC, "dataset", "pairs.parquet"))
    spk = pd.read_parquet(os.path.join(AC, "dataset", "speakers.parquet"))
    gender = dict(zip(spk["spk_id"], spk["gender"]))
    df["g"] = df["spk_id"].map(gender)

    print("=== JVS per-phoneme-type median duration (ms) ===")
    types = ["a", "i", "u", "e", "o", "cl", "N"]
    print(f"{'phone':6} {'M':>8} {'F':>8}  ratio F/M")
    for t in types:
        m = df[(df["phone"] == t) & (df["g"] == "M") & (df["dur_ms"] > 0)]["dur_ms"]
        f = df[(df["phone"] == t) & (df["g"] == "F") & (df["dur_ms"] > 0)]["dur_ms"]
        if len(m) and len(f):
            print(f"{t:6} {m.median():8.1f} {f.median():8.1f}  {f.median()/m.median():.2f}")

    print("\n=== mora defects vs model expectation ===")
    FILES = [
        ("インターネットってなに1.wav", "インターネットってなに"),
        ("インターネットってなに2.wav", "インターネットってなに"),
        ("前に進んでください.wav", "まえにすすんでください"),
        ("後ろに見てください.wav", "うしろにみてください"),
        ("後ろにみってください.wav", "うしろにみってください"),
    ]
    for name, text in FILES:
        p = os.path.join("/mnt/d/自研模型/test-audio", name)
        if not os.path.exists(p):
            continue
        spans, _ = align(p, text, CTC)
        exp = expected_ms(text)
        # expected per mora = sum of its phones
        groups = group_morae(spans)
        ratios, detail = [], []
        idx = 0
        for g in groups:
            n = len(g)
            e = sum(exp[idx: idx + n]) if idx + n <= len(exp) else None
            idx += n
            d = (g[-1]["end"] - g[0]["start"]) * 1000
            if e and e > 10:
                ratios.append(d / e)
                detail.append((g[0]["phone"], round(d), round(e), round(d / e, 2)))
        if not ratios:
            continue
        flags = [(ph, d, e, r) for ph, d, e, r in detail if r < 0.6 or r > 1.6]
        print(f"  {name:26} morae={len(ratios)} "
              f"median ratio={np.median(ratios):.2f}")
        for ph, d, e, r in flags:
            tag = "偏短(可能漏)" if r < 0.6 else "偏长(可能多)"
            print(f"      {ph:4} 实测{d:4}ms 预期{e:4}ms → {r:.2f}x  {tag}")


if __name__ == "__main__":
    main()
