#!/usr/bin/env python3
"""Prove the fragment-g2p bug and validate the whole-string g2p fix.

The bug: phase2_mora.actual_morae() g2p's each ASR word fragment in isolation. A bare
kanji fragment gets its standalone dictionary reading, which can have MORE morae than it
had in context, producing a phantom mora:
    進  (in すすんで)  ->  g2p("進")  = ススム   -> 3 morae, but context has ス・ス (2)
    応  (in おう/こたえ) -> g2p("応") = コタエ    -> 3 morae
The phantom mora is then reported as 余剰モーラ and the containing word gets surgically
replaced -- i.e. correct speech is "repaired".
"""
import os
import sys

import pyopenjtalk

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from phase2_mora import kana_of, split_morae  # noqa: E402

print("=" * 78)
print("A. fragment vs whole-string g2p")
print("=" * 78)
CASES = [
    (["前に", "進", "んで", "ください"], "まえにすすんでください"),
    (["マルチデバイスに", "対", "応"], "マルチデバイスに対応"),
    (["後ろに", "見", "て", "ください"], "うしろにみてください"),
]
for frags, text in CASES:
    frag_morae = []
    for f in frags:
        frag_morae += split_morae(kana_of(f))
    whole = split_morae(kana_of("".join(frags)))
    truth = split_morae(kana_of(text))
    print(f"\n  fragments      : {frags}")
    print(f"  per-fragment   : {frag_morae}  ({len(frag_morae)} morae)")
    print(f"  whole-string   : {whole}  ({len(whole)} morae)")
    print(f"  true reading   : {truth}  ({len(truth)} morae)")
    print(f"  fragment bug   : {'YES +%d' % (len(frag_morae)-len(whole)) if len(frag_morae)!=len(whole) else 'no'}")
    print(f"  whole == truth : {'OK' if whole == truth else 'MISMATCH'}")

print()
print("=" * 78)
print("B. how often does isolated g2p inflate a kanji fragment?")
print("=" * 78)
KANJI = "進応見前後行来食飲読書聞話立座寝起帰着持待取作使用買売貸借送届届調変更換直治済済開閉続止始終"
bad = []
for ch in dict.fromkeys(KANJI):
    g = kana_of(ch)
    bad.append((ch, g, len(split_morae(g))))
print(f"  {'kanji':6} {'g2p':10} morae")
for ch, g, n in bad:
    print(f"  {ch:6} {g:10} {n}")

print()
print("=" * 78)
print("C. what the staged run actually heard")
print("=" * 78)
import glob
import json
W = os.path.join(AC, "test_inbox", "out", "_work")
for p in sorted(glob.glob(os.path.join(W, "前に進んで*asr2.json"))) + \
         sorted(glob.glob(os.path.join(W, "前に進んで*tts_asr.json"))):
    d = json.load(open(p, encoding="utf-8"))
    for k, v in d.items():
        words = v.get("words", [])
        print(f"\n  {os.path.basename(p)}")
        print(f"    asr text : {v.get('text')!r}")
        print(f"    frag morae: {[m for w in words for m in split_morae(kana_of(w['word']))]}")
        print(f"    whole    : {split_morae(kana_of(''.join(w['word'] for w in words)))}")
