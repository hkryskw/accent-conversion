#!/usr/bin/env python3
"""Inspect OpenJTalk frontend nodes for accent-phrase structure of rec17's text."""
import pyopenjtalk

TEXT = "心からの自信が満ちた"
for n in pyopenjtalk.run_frontend(TEXT):
    keys = {k: n.get(k) for k in ("string", "pos", "read", "pron", "acc", "mora_size",
                                  "chain_flag", "chain_rule", "mora_position")}
    print(keys)
print("\nfullcontext first label:")
try:
    fc = pyopenjtalk.extract_fullcontext(TEXT)
    print(fc[0])
except Exception as e:
    print("err", e)
