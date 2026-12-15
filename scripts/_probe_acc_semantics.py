#!/usr/bin/env python3
"""Decide what NJD `acc` means, using minimal pairs whose standard accent is unambiguous.

Classic Tokyo accent minimal sets (NHK accent dictionary):
  箸 はし = [1] atamadaka  H-L
  橋 はし = [2] odaka      L-H (fall on the following particle)
  端 はし = [0] heiban     L-H (no fall)
  雨 あめ = [1] atamadaka  H-L
  飴 あめ = [0] heiban     L-H
  花 はな = [2] odaka

Hypothesis: acc == accent nucleus position in morae, with 0 == heiban.
"""
import pyopenjtalk

CASES = [
    ("箸", 1), ("橋", 2), ("端", 0),
    ("雨", 1), ("飴", 0), ("花", 2),
    ("ねこ", 1), ("こころ", 2), ("かさ", 1),
]

print(f"{'input':6} {'read':8} {'pron':8} {'acc':>4} {'mora':>5} {'expect':>7}  verdict")
print("-" * 62)
ok = bad = 0
for w, exp in CASES:
    nodes = pyopenjtalk.run_frontend(w)
    content = [n for n in nodes if n.get("pos") not in ("記号", "特殊")]
    if not content:
        print(f"{w:6} <no content node>")
        continue
    rd = "/".join(n.get("read", "") for n in content)
    pr = "/".join(n.get("pron", "") for n in content)
    accs = [n.get("acc") for n in content]
    moras = [n.get("mora_size") for n in content]
    acc = accs[-1] if len(set(accs)) == 1 else accs
    if acc == exp:
        ok += 1
        v = "OK"
    else:
        bad += 1
        v = f"MISMATCH (exp {exp})"
    print(f"{w:6} {rd:8} {pr:8} {str(acc):>4} {str(moras):>5} {exp:>7}  {v}")

print("-" * 62)
print(f"matches {ok} / {ok + bad}")

print("\n=== kana input + particle (does acc go phrase-level?) ===")
for w in ["はし", "はしを", "はしが", "あめ", "あめが", "さくら", "さくらが"]:
    nodes = pyopenjtalk.run_frontend(w)
    row = [(n.get("read"), n.get("acc"), n.get("mora_size")) for n in nodes
           if n.get("pos") not in ("記号", "特殊")]
    print(f"  {w:8} {row}")
