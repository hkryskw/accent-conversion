#!/usr/bin/env python3
"""Probe pyopenjtalk.estimate_accent — the API the previous session never tried."""
import inspect
import json

import pyopenjtalk

print("=== signature ===")
try:
    print(inspect.signature(pyopenjtalk.estimate_accent))
except Exception as e:
    print("n/a", e)

print("\n=== docstring ===")
print(inspect.getdoc(pyopenjtalk.estimate_accent))

print("\n=== source file ===")
print(inspect.getsourcefile(pyopenjtalk.estimate_accent))

print("\n" + "=" * 70)
WORDS = ["あたま", "さくら", "ねこ", "こころ", "いもうと", "はし", "かさ",
         "まえにすすんでください", "うしろにみてください"]
for w in WORDS:
    print(f"\n--- {w}")
    try:
        r = pyopenjtalk.estimate_accent(w)
        print(json.dumps(r, ensure_ascii=False, indent=2, default=str))
    except Exception as e:
        print(f"  ERROR {type(e).__name__}: {e}")
