#!/usr/bin/env python3
"""Read the accent nucleus from pyopenjtalk (no training: it is lexicon data).

HTS full-context field A = "a1+a2+a3", where a1 is the mora position relative to the
accent nucleus (0 = this mora carries the nucleus). We validate against five words whose
standard Tokyo accent is known.
"""
import re
import sys

import pyopenjtalk

# standard: 0 = heiban (no drop inside the word), k = drop after mora k
EXPECT = {"橋": 0, "箸": 1, "こころ": 2, "たまご": 2, "いもうと": 0, "はし": None}


VOWELS = set("a i u e o I U".split())


def labels_info(text):
    """Return [(phone, a1)] for every label (a1 = mora offset from the nucleus)."""
    out = []
    for lab in pyopenjtalk.extract_fullcontext(text):
        first = lab.split("/")[0]              # e.g. "sil-h+a=sh"
        m = re.search(r"A:(-?\d+|xx)\+", lab)
        a1 = int(m.group(1)) if (m and m.group(1) != "xx") else None
        ph = first.split("+")[0].split("-")[-1]
        out.append((ph, a1))
    return out


def nucleus(text, verbose=False):
    """Mora count and nucleus position (1-based). 0 means "no nucleus in the word".

    Each mora is 1-2 labels (consonant + vowel); the nucleus mora is the group whose
    a1 == 0. Counting labels instead of morae was the original bug.
    """
    info = labels_info(text)
    keep = [(p, a) for p, a in info if p not in ("sil", "pau", "xx", "")]
    groups, cur = [], []
    for ph, a1 in keep:
        cur.append((ph, a1))
        if ph in VOWELS or ph in ("N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    nuc = 0
    for i, g in enumerate(groups, start=1):
        if any(a == 0 for _, a in g):
            nuc = i
            break
    if verbose:
        print(f"    labels: {keep}")
        print(f"    morae : {[[p for p, _ in g] for g in groups]}")
    return len(groups), nuc


if __name__ == "__main__":
    print(f"{'word':8} {'mora':>5} {'nucleus':>8} {'standard':>9}  ok")
    bad = 0
    for w, exp in EXPECT.items():
        n, k = nucleus(w, verbose=(w == "こころ"))
        ok = "" if exp is None else ("OK" if k == exp else f"MISMATCH(exp {exp})")
        if exp is not None and k != exp:
            bad += 1
        print(f"{w:8} {n:5d} {k:8d} {str(exp):>9}  {ok}")
    print(f"\nmismatches: {bad}")
