#!/usr/bin/env python3
"""Verify the register-split session baseline end to end.

What must hold:
  1. long correct sentences -> 0 flags, no confidence downgrade
  2. slow reading (2x) -> no warning, only context
  3. isolated short word -> judged against the SHORT band, not the sentence band
  4. after enough short takes, the short band exists and short phrases become judgeable
  5. a deliberately stretched mora is still caught
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import (SESSION_PATH, analyze, band_for, load_session,  # noqa: E402
                         update_session)

INBOX = os.path.join(AC, "test_inbox")
BASE = "/mnt/d/自研模型/test-audio"

if os.path.exists(SESSION_PATH):
    os.remove(SESSION_PATH)

LONG = [("前に進んでください.wav", "まえにすすんでください"),
        ("後ろに見てください.wav", "うしろにみてください")]
SHORT = [("橋.wav", "はし"), ("箸.wav", "はし"),
         ("kokoro_correct.wav", "こころ"), ("tamago_correct.wav", "たまご")]

print("=" * 78)
print("1. 建立长句基线（连续语句语域）")
print("=" * 78)
for name, text in LONG:
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        continue
    sess = load_session()
    lines, f, st = analyze(p, text, session=sess)
    update_session(st["med_meas"], st["n_morae"])
    print(f"  {name:26} band={st['band']} med={st['med_meas']}ms flags={len(f)}")
s = load_session()
print(f"  long band median = {s['bands']['long']['median']} ms  "
      f"short band median = {s['bands']['short']['median']}")

print()
print("=" * 78)
print("2. 短句：先用句内中位数（短句语域还没样本），不应产生假阳性")
print("=" * 78)
for name, text in SHORT:
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    sess = load_session()
    lines, f, st = analyze(p, text, session=sess)
    print(f"\n{name}  n={st['n_morae']} band={st['band']} bl={st['baseline_ms']}ms "
          f"flags={len(f)}")
    for ln in lines:
        print("  " + ln)

print()
print("=" * 78)
print("3. 把短句本身喂进短句语域，再判同一批 —— 现在应有可比基线")
print("=" * 78)
for name, text in SHORT:
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    sess = load_session()
    _, _, st = analyze(p, text, session=sess)
    update_session(st["med_meas"], st["n_morae"])
s = load_session()
print(f"  short band recent = {s['bands']['short']['recent_mora_ms']}")
print(f"  short band median = {s['bands']['short']['median']} ms")
print()
for name, text in SHORT:
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    sess = load_session()
    lines, f, st = analyze(p, text, session=sess)
    print(f"{name:22} bl={st['baseline_ms']}ms flags={len(f)}")
    for ln in lines[2:]:
        print("  " + ln)

print()
print("=" * 78)
print("4. 长句仍应 0 告警（回归）")
print("=" * 78)
sess = load_session()
for name, text in LONG:
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        continue
    lines, f, st = analyze(p, text, session=sess)
    print(f"{name:26} flags={len(f)}  bl={st['baseline_ms']}ms  tempo={st['tempo']}")
    for ln in lines:
        print("  " + ln)

print()
print("=" * 78)
print("5. 人为拉伸一拍：仍应被抓到")
print("=" * 78)
p = os.path.join(BASE, "前に進んでください.wav")
if os.path.exists(p):
    import soundfile as sf
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # insert 300 ms of the middle of the signal into its own position -> one mora doubles
    mid = len(y) // 2
    y2 = np.concatenate([y[:mid], y[mid:mid + int(0.3 * sr)], y[mid:]])
    tmp = "/tmp/_stretch_test.wav"
    sf.write(tmp, y2, sr)
    sess = load_session()
    lines, f, st = analyze(tmp, "まえにすすんでください", session=sess)
    print(f"stretched file: flags={len(f)}")
    for ln in lines:
        print("  " + ln)
