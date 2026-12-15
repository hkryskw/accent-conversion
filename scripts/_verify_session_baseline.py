#!/usr/bin/env python3
"""Rebuild the session baseline from clean long utterances, then verify the short-sentence
improvement. Run order matters: the baseline must exist for the shrink to do anything.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import (SESSION_PATH, analyze, load_session, update_session)  # noqa: E402

BASE = "/mnt/d/自研模型/test-audio"
INBOX = os.path.join(AC, "test_inbox")

# ---- 1. worst case: no baseline at all (short utterances) --------------------
print("=" * 78)
print("1. 无会话基线时，短句的基准有多离谱（旧行为）")
print("=" * 78)
for name, text in (("橋.wav", "はし"), ("箸.wav", "はし"),
                   ("kokoro_correct.wav", "こころ"), ("tamago_correct.wav", "たまご")):
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    _, f, st = analyze(p, text, speaker_mora_ms=None)
    print(f"  {name:22} {st.get('n_morae')} 拍  基准={st.get('baseline_ms')}ms  "
          f"flags={len(f)}")

# ---- 2. build a baseline from clean long utterances -------------------------
print()
print("=" * 78)
print("2. 用干净长句建立会话基线")
print("=" * 78)
if os.path.exists(SESSION_PATH):
    os.remove(SESSION_PATH)
for name, text in (("前に進んでください.wav", "まえにすすんでください"),
                   ("後ろに見てください.wav", "うしろにみてください")):
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        continue
    sess = load_session()
    _, f, st = analyze(p, text, speaker_mora_ms=sess.get("speaker_mora_ms"))
    if st:
        update_session(st["med_meas"], st["n_morae"])
        print(f"  {name:26} {st['n_morae']} 拍  句中位={st['med_meas']}ms  "
              f"flags={len(f)}")
sess = load_session()
print(f"  -> speaker_mora_ms = {sess['speaker_mora_ms']} ms  "
      f"(n={sess['n']}, recent={sess['recent_mora_ms']})")

# ---- 3. same short utterances, now with the baseline -----------------------
print()
print("=" * 78)
print("3. 有会话基线后，短句基准被收缩到合理区间")
print("=" * 78)
for name, text in (("橋.wav", "はし"), ("箸.wav", "はし"),
                   ("kokoro_correct.wav", "こころ"), ("tamago_correct.wav", "たまご")):
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    _, f0, st0 = analyze(p, text, speaker_mora_ms=None)
    _, f1, st1 = analyze(p, text, speaker_mora_ms=sess["speaker_mora_ms"])
    print(f"  {name:22} 无基线基准={st0.get('baseline_ms'):>6}ms  "
          f"有基线基准={st1.get('baseline_ms'):>6}ms  "
          f"flags {len(f0)} -> {len(f1)}")

# ---- 4. long "correct" sentences unaffected --------------------------------
print()
print("=" * 78)
print("4. 正确长句仍应 0 告警")
print("=" * 78)
for name, text in (("前に進んでください.wav", "まえにすすんでください"),
                   ("後ろに見てください.wav", "うしろにみてください")):
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        continue
    lines, f, st = analyze(p, text, speaker_mora_ms=sess["speaker_mora_ms"])
    print(f"\n{name}  flags={len(f)}")
    for ln in lines:
        print(ln)
