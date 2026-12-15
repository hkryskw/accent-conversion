#!/usr/bin/env python3
"""Verify chain_flag semantics before building the AP skeleton on top of it.

Hypothesis (OpenJTalk NJD): chain_flag == 1 means "merge with the NEXT word into the same
accent phrase", 0 means "break after this node". Check against phrases whose AP structure is
unambiguous:
    はしを          -> ハシ + ヲ   = ONE phrase
    また、         -> マタ + pause = break
    こころが       -> ココロ + ガ = ONE phrase
"""
import pyopenjtalk

CASES = ["はしを", "こころが", "また、東寺のように", "ねこがすきです",
         "コンピュータゲームのメーカーや"]

for text in CASES:
    print("=" * 70)
    print(text)
    nodes = pyopenjtalk.run_frontend(text)
    for n in nodes:
        if n.get("pos") in ("記号", "特殊"):
            continue
        print(f"  {n.get('string',''):8} read={n.get('read',''):10} "
              f"pos={n.get('pos',''):6} mora={n.get('mora_size')} acc={n.get('acc')} "
              f"chain_flag={n.get('chain_flag')} chain_rule={n.get('chain_rule')}")
