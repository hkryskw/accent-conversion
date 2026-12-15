#!/usr/bin/env python3
"""③ final: fixed mora grouping + median-ratio normalisation."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402
from p5_edit import expected_ms  # noqa: E402

VOWELS = set("a i u e o I U".split())
SPECIAL = {"cl", "N"}
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")


def mora_groups(spans):
    """consonant cluster + vowel = one mora; cl / N stand alone."""
    groups, cur = [], []
    for s in spans:
        ph = s["phone"]
        if s["start"] is None or ph in ("sil", "pau"):
            continue
        if ph in SPECIAL:
            if cur:
                groups.append(cur)
                cur = []
            groups.append([s])
            continue
        if ph in VOWELS:
            cur.append(s)
            groups.append(cur)
            cur = []
        else:
            cur.append(s)
    if cur:
        groups.append(cur)
    return groups


RATIO_LO, RATIO_HI = 0.6, 1.6


def check(name, text):
    p = os.path.join("/mnt/d/自研模型/test-audio", name)
    if not os.path.exists(p):
        p = os.path.join(AC, "my_shadowing_16k", name)
    if not os.path.exists(p):
        print(f"  {name}: missing")
        return
    spans, _ = align(p, text, CTC)
    exp = expected_ms(text)
    groups = mora_groups(spans)
    rows, idx = [], 0
    for g in groups:
        n = len(g)
        e = sum(exp[idx: idx + n]) if idx + n <= len(exp) else None
        idx += n
        d = (g[-1]["end"] - g[0]["start"]) * 1000
        if e and e > 10:
            rows.append((g[0]["phone"], round(d), round(e), d / e))
    if not rows:
        print(f"  {name}: no usable morae")
        return
    med = float(np.median([r[3] for r in rows]))
    print(f"  {name}  morae={len(rows)}  句中位比值={med:.2f}")
    flagged = []
    for ph, d, e, r in rows:
        rel = r / med
        if rel > RATIO_HI:
            flagged.append((ph, d, e, rel, "偏长/多读"))
        elif rel < RATIO_LO:
            flagged.append((ph, d, e, rel, "偏短/漏读"))
    if not flagged:
        print("      无异常")
    for ph, d, e, rel, tag in flagged:
        print(f"      {ph:4} 实测{d:4}ms 预期{e:4}ms 相对{rel:.2f}x  {tag}")


print("=== ③ 归一化后的异常检测 ===")
for name, text in [
    ("インターネットってなに1.wav", "インターネットってなに"),
    ("インターネットってなに2.wav", "インターネットってなに"),
    ("後ろにみってください.wav", "うしろにみってください"),
    ("後ろに見てください.wav", "うしろにみてください"),
    ("前に進んでください.wav", "まえにすすんでください"),
]:
    check(name, text)
