#!/usr/bin/env python3
"""Probe pyopenjtalk.run_frontend output (tokenisation we can align ASR words to)."""
import pyopenjtalk

text = "また、東寺のように、五大明王と呼ばれる、主要な明王の中央に配されることも多い。"
fe = pyopenjtalk.run_frontend(text)
print("n_tokens:", len(fe))
for t in fe[:8]:
    print({k: t[k] for k in ("string", "pron", "pos", "pos_group1", "acc", "mora_size") if k in t})
print("\n-- g2p per token --")
for t in fe[:6]:
    print(f"  {t['string']:10} -> {pyopenjtalk.g2p(t['string'])}")
print("\n-- full g2p --")
print(pyopenjtalk.g2p(text))
