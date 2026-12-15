#!/usr/bin/env python3
"""Regression tests for accent_nucleus (word-level accent from NJD `acc`).

Design rule for this file: only ASSERT on accent facts that no dictionary or textbook
disputes. Everything I merely "remember" is printed for human confirmation instead of
being asserted -- baking a wrong guess into a test is exactly how the previous session
got 5/8 verdicts that blamed the learner for correct speech.

Run: /root/ac-env/bin/python scripts/test_accent_nucleus.py
"""
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_nucleus import (describe, internal_drop, kind, nucleus, pattern,  # noqa: E402
                            words)

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILS.append(name)


print("=" * 78)
print("1. textbook minimal pairs (asserted)")
print("=" * 78)
# 箸/橋/端 and 雨/飴 are the canonical examples in every Japanese phonetics course;
# 花[2] completes the 2-mora odaka pattern.
ASSERT_ACC = [("箸", 1), ("橋", 2), ("端", 0), ("雨", 1), ("飴", 0), ("花", 2),
              ("こころ", 2), ("かさ", 1)]
for w, exp in ASSERT_ACC:
    got = nucleus(w)[1]
    check(f"{w} acc == {exp}", got == exp, f"got {got}  ({describe(w)})")

print()
print("=" * 78)
print("2. structural invariants")
print("=" * 78)
for w in ("箸", "橋", "端", "雨", "飴", "花", "こころ", "かさ", "さくら", "あたま"):
    rec = words(w)[0]
    n, acc, pat = rec["mora_n"], rec["acc"], rec["pattern"]
    check(f"{w}: pattern length == mora_n ({n})", len(pat) == n, f"{pat}")
    # heiban and odaka both stay high through the last mora
    if rec["kind"] in ("heiban", "odaka"):
        check(f"{w}: {rec['kind']} has no internal drop", internal_drop(acc, n) == 0)
        check(f"{w}: last mora is H", pat[-1] == "H", f"{pat}")
    if rec["kind"] == "atamadaka":
        check(f"{w}: atamadaka drops after mora 1", internal_drop(acc, n) == 1, f"{pat}")
    if rec["kind"] == "nakadaka":
        check(f"{w}: nakadaka drops after mora {acc}",
              internal_drop(acc, n) == acc and pat[acc - 1] == "H" and pat[acc] == "L",
              f"{pat}")

print()
print("=" * 78)
print("3. pattern() unit checks")
print("=" * 78)
check("heiban 3 morae -> L H H", pattern(0, 3) == ["L", "H", "H"], pattern(0, 3))
check("atamadaka 2 -> H L", pattern(1, 2) == ["H", "L"], pattern(1, 2))
check("nakadaka 2 of 3 -> L H L", pattern(2, 3) == ["L", "H", "L"], pattern(2, 3))
check("odaka 3 of 3 -> L H H", pattern(3, 3) == ["L", "H", "H"], pattern(3, 3))
check("empty morae -> []", pattern(0, 0) == [])
check("kind(0,3) heiban", kind(0, 3) == "heiban")
check("kind(3,3) odaka", kind(3, 3) == "odaka")

print()
print("=" * 78)
print("4. multi-word text gives one record per content word")
print("=" * 78)
ws = words("まえにすすんでください")
check("multi-word returns >1 record", len(ws) >= 2, [w["surface"] for w in ws])
check("no record has acc=None", all(w["acc"] is not None for w in ws),
      [(w["surface"], w["acc"]) for w in ws])
print(f"    {describe('まえにすすんでください')}")

print()
print("=" * 78)
print("5. REPORT ONLY - dictionary answer for words whose accent I am NOT asserting")
print("=" * 78)
print("   (confirm these against NHK/OJAD; if the dictionary is right, the old")
print("    hand-written EXPECT tables in accent_detect.py / DELIVERY 8.6 were wrong)")
for w in ("あたま", "さくら", "いもうと", "たまご", "ねこ", "山", "川", "水", "空", "犬"):
    print(f"    {w:8} {describe(w)}")

print()
print("=" * 78)
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL PASS")
