#!/usr/bin/env python3
"""① accent-phrase splitting from HTS labels; ③ mora defects from FORCED alignment."""
import os
import re
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import pyopenjtalk  # noqa: E402
from align_phones import align  # noqa: E402

VOWELS = set("a i u e o I U".split())
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")


# ---------------------------------------------------------------- ①
def parse_a(lab):
    m = re.search(r"A:([^/]+)", lab)
    if not m:
        return None
    parts = m.group(1).split("+")
    if any(p == "xx" for p in parts):
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def mora_levels(text):
    """Return [(mora_phones, a1, a2, a3)] for each mora."""
    labels = pyopenjtalk.extract_fullcontext(text)
    rows = []
    for lab in labels:
        ph = lab.split("/")[0].split("+")[0].split("-")[-1]
        if ph in ("sil", "pau", "xx", ""):
            continue
        a = parse_a(lab)
        if a is None:
            continue
        rows.append((ph, a))
    # group phones into morae, keep the value of the vowel
    groups, cur = [], []
    for ph, a in rows:
        cur.append((ph, a))
        if ph in VOWELS or ph in ("N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return [[(p, a) for p, a in g] for g in groups]


def split_phrases(groups, verbose=False):
    """Split at a2/a3 changes or an a1 jump backwards."""
    phrases, cur = [], []
    prev = None
    for g in groups:
        a = next((x for _, x in g if x is not None), None)
        if a is None:
            cur.append(g)
            continue
        if prev is not None:
            a1_prev, a2_prev, a3_prev = prev
            if (a[1] != a2_prev) or (a[2] != a3_prev) or (a[0] < a1_prev):
                phrases.append(cur)
                cur = []
        cur.append(g)
        prev = a
    if cur:
        phrases.append(cur)
    return phrases


def pattern_of(phrase):
    """L/H per mora, and the nucleus index, from a2."""
    a = next((x for _, x in phrase[0] if x is not None), None)
    n = len(phrase)
    if a is None:
        return [0] * n, 0
    a2 = a[1]
    if a2 == 0:
        return [0] + [1] * (n - 1), 0          # heiban
    if a2 == 1:
        return [1] * n, 1                       # atamadaka
    return [0] + [1] * (a2 - 1) + [0] * (n - a2), a2


print("=== ① accent phrases ===")
for w, std in [("あたま", "頭高"), ("さくら", "中高"), ("ねこ", "平板"),
               ("くるま", "平板"), ("こころ", "中高"), ("たまご", "中高"),
               ("いもうと", "尾高"), ("はし", "?")]:
    g = mora_levels(w)
    ph = split_phrases(g)
    desc = []
    for p in ph:
        lv, k = pattern_of(p)
        desc.append(f"{len(p)}拍 L/H={lv} 核={k}")
    print(f"  {w:8} {std:4} phrases={len(ph)}  {'; '.join(desc)}")


# ---------------------------------------------------------------- ③
def mora_defects(wav, text, ckpt=CTC):
    from align_phones import align as _al
    spans, _ = _al(wav, text, ckpt)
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
    durs = [(g[0]["start"], g[-1]["end"], g[-1]["end"] - g[0]["start"]) for g in groups]
    if not durs:
        return []
    base = float(np.median([d for _, _, d in durs]))
    out = []
    for (a, b, d) in durs:
        out.append((a, b, d, d / base))
    return out, base


print("\n=== ③ mora durations (forced alignment) ===")
FILES = [
    ("インターネットってなに1.wav", "インターネットってなに"),
    ("前に進んでください.wav", "まえにすすんでください"),
    ("後ろに見てください.wav", "うしろにみてください"),
]
for name, text in FILES:
    p = os.path.join("/mnt/d/自研模型/test-audio", name)
    if not os.path.exists(p):
        continue
    res = mora_defects(p, text)
    if not res:
        continue
    durs, base = res
    flags = []
    for i, (a, b, d, r) in enumerate(durs):
        if r < 0.55:
            flags.append(f"#{i}({r:.2f}x→短)")
        elif r > 1.65:
            flags.append(f"#{i}({r:.2f}x→长)")
    print(f"  {name:28} base={base*1000:.0f}ms morae={len(durs)} "
          f"异常: {flags if flags else '无'}")
