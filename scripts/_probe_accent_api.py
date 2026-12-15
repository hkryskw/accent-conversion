#!/usr/bin/env python3
"""① ground truth: what accent information can pyopenjtalk actually give us?

Tests the exact claim in SESSION_STATE.md: "HTS A field has no discriminative accent
(あたま / さくら have identical a1)". If that is wrong, ① gets much cheaper.
"""
import json
import re

import pyopenjtalk

WORDS = {
    "あたま": "atamadaka  H-L-L   nucleus after mora 1",
    "さくら": "nakadaka   L-H-L   nucleus after mora 2",
    "ねこ":   "heiban     L-H     no nucleus",
    "こころ": "nakadaka   L-H-L   nucleus after mora 2",
    "いもうと": "odaka    L-H-H-H↓ nucleus after mora 4",
    "はし":   "heiban     L-H     (橋)",
    "かさ":   "atamadaka  H-L     (傘)",
}

print("=" * 78)
print("pyopenjtalk", getattr(pyopenjtalk, "__version__", "?"))
print("public API:", sorted(n for n in dir(pyopenjtalk) if not n.startswith("_")))

print()
print("=" * 78)
print("run_frontend() node keys / acc / mora_size")
print("=" * 78)
for w in WORDS:
    nodes = pyopenjtalk.run_frontend(w)
    print(f"\n--- {w}  ({WORDS[w]})")
    if nodes:
        print("  keys:", sorted(nodes[0].keys()))
    for nd in nodes:
        keep = {k: nd.get(k) for k in
                ("string", "pos", "read", "pron", "acc", "mora_size",
                 "pos_group1", "ctype", "cform") if k in nd}
        print("   ", json.dumps(keep, ensure_ascii=False))

print()
print("=" * 78)
print("Raw HTS full-context labels for あたま vs さくら (do A fields differ?)")
print("=" * 78)
for w in ("あたま", "さくら"):
    print(f"\n--- {w}")
    for lab in pyopenjtalk.extract_fullcontext(w):
        ph = lab.split("/")[0]
        am = re.search(r"/A:([^/]+)", lab)
        fm = re.search(r"/F:([^/]+)", lab)
        print(f"  {ph:18} A={am.group(1) if am else '-':10} F={fm.group(1) if fm else '-'}")
