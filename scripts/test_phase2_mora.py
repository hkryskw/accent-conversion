#!/usr/bin/env python3
"""Regression tests for mora-level error detection (phase2_mora).

Run:  /root/ac-env/bin/python scripts/test_phase2_mora.py
Exit code 0 = all pass.

The case that motivated these: g2p on an isolated ASR fragment invented morae the
sentence never had, so correct speech got "repaired". These tests pin the whole-string
behaviour so that regression cannot come back silently.
"""
import glob
import json
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from phase2_mora import actual_morae, detect, kana_of, split_morae, target_morae  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILS.append(name)


def words_of(frags):
    """Fake ASR word timings: each fragment gets an equal slice."""
    n = len(frags)
    return [{"word": f, "start": i * 0.2, "end": (i + 1) * 0.2} for i, f in enumerate(frags)]


print("=" * 78)
print("1. isolated kanji fragments must NOT inflate the mora count")
print("=" * 78)
CASES = [
    (["前に", "進", "んで", "ください"], "まえにすすんでください"),
    (["マルチデバイスに", "対", "応"], "マルチデバイスに対応"),
    (["後ろに", "見", "て", "ください"], "うしろにみてください"),
]
for frags, truth in CASES:
    got = [m for m, _, _ in actual_morae(words_of(frags))]
    want = target_morae(truth)
    check(f"{frags} -> {len(want)} morae", got == want, f"got {got} want {want}")

print()
print("=" * 78)
print("2. a correct utterance must produce ZERO errors")
print("=" * 78)
for frags, truth in CASES:
    _, errors, tgt, act = detect(truth, words_of(frags))
    check(f"{truth}: 0 errors", not errors, f"got {errors}")

print()
print("=" * 78)
print("3. real ASR output on disk must not invent phantom morae")
print("=" * 78)
WORK = os.path.join(AC, "test_inbox", "out", "_work")
REAL = {
    "前に進んでください_asr2.json": "まえにすすんでください",
    "massugu-test_asr2.json": "まっすぐ前に進んでください",
    "test_s10_asr2.json": "スマートフォンからフィーチャーフォンまでマルチデバイスに対応",
}
for fn, truth in REAL.items():
    p = os.path.join(WORK, fn)
    if not os.path.exists(p):
        print(f"  skip  {fn} (not on disk)")
        continue
    d = json.load(open(p, encoding="utf-8"))
    words = list(d.values())[0]["words"]
    got = [m for m, _, _ in actual_morae(words)]
    want = target_morae(truth)
    check(f"{fn}: {len(got)} morae == target {len(want)}", got == want,
          f"\n         got  {got}\n         want {want}")

print()
print("=" * 78)
print("4. genuine errors are STILL detected (no over-correction)")
print("=" * 78)
# detect(text, words): `text` is what the learner SHOULD have said, `words` is ASR of
# what they actually said. The classic minimal pair: target みて, spoken みって.
_, errors, tgt, act = detect("うしろにみてください",
                             words_of(["後ろに", "見って", "ください"]))
has_cl = any(e["expected"] == "ッ" or e["heard"] == "ッ" for e in errors)
check("extra ッ still detected (said みって, target みて)",
      len(act) == len(tgt) + 1 and has_cl,
      f"tgt={len(tgt)} act={len(act)} errors={errors}")

# a wrong consonant must still be flagged
_, errors2, tgt2, act2 = detect("まえにすすんでください",
                                words_of(["前に", "すつんで", "ください"]))
check("consonant confusion still detected", bool(errors2) or len(act2) != len(tgt2),
      f"tgt={len(tgt2)} act={len(act2)} errors={errors2}")

print()
print("=" * 78)
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL PASS")
