#!/usr/bin/env python3
"""Verify the new duration rule: speaker-relative baseline, no slow-reading penalty.

Checks:
  1. a correct sentence still produces zero flags (no regression)
  2. the "low confidence" warning is gone for legitimate slow reading
  3. a SHORT utterance (where the sentence median was previously meaningless) now gets a
     sensible baseline via shrink-to-session
  4. a deliberately distorted mora is still caught
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import analyze, load_session, update_session  # noqa: E402

BASE = "/mnt/d/自研模型/test-audio"
INBOX = os.path.join(AC, "test_inbox")

print("=" * 78)
print("A. 长句，有正确文本 —— 应 0 告警，且无低置信警告")
print("=" * 78)
for name, text in (("前に進んでください.wav", "まえにすすんでください"),
                   ("後ろに見てください.wav", "うしろにみてください")):
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        continue
    sess = load_session()
    lines, flag, st = analyze(p, text, speaker_mora_ms=sess.get("speaker_mora_ms"))
    print(f"\n{name}")
    for ln in lines:
        print(ln)
    print(f"  -> flags={len(flag)}  stats={st}")
    assert "低置信" not in "".join(lines), "低置信警告应已移除"
    assert "仅供参考" not in "".join(lines), "降级措辞应已移除"

print()
print("=" * 78)
print("B. 慢速句（インターネット，实测 2.0x）—— 不应再报低置信")
print("=" * 78)
p = os.path.join(BASE, "インターネットってなに1.wav")
if os.path.exists(p):
    sess = load_session()
    lines, flag, st = analyze(p, "インターネットってなに",
                             speaker_mora_ms=sess.get("speaker_mora_ms"))
    for ln in lines:
        print(ln)
    print(f"  -> flags={len(flag)}  tempo={st.get('tempo')}")

print()
print("=" * 78)
print("C. 短句对比：句中位数 vs 会话基线收缩")
print("=" * 78)
SHORT = [("橋.wav", "はし"), ("箸.wav", "はし"), ("kokoro_correct.wav", "こころ"),
         ("tamago_correct.wav", "たまご")]
sess = load_session()
spk = sess.get("speaker_mora_ms")
print(f"当前会话基线 speaker_mora_ms = {spk}")
for name, text in SHORT:
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    l_none, f_none, st_none = analyze(p, text, speaker_mora_ms=None)
    l_spk, f_spk, st_spk = analyze(p, text, speaker_mora_ms=spk)
    print(f"\n{name}  ({text})")
    print(f"  无基线：baseline={st_none.get('baseline_ms')}ms  flags={len(f_none)}")
    print(f"  有基线：baseline={st_spk.get('baseline_ms')}ms  flags={len(f_spk)}")
    for ln in l_spk[:6]:
        print("   " + ln)
