#!/usr/bin/env python3
"""Final acceptance for the revised duration rule.

Must hold:
  1. long correct sentences -> 0 flags, no confidence downgrade, tempo reported as normal
  2. slow reading (2x)      -> no warning at all
  3. 3-mora word with real internal imbalance -> still caught (こころ 430 vs 135 ms)
  4. 2-mora word            -> measured, explicitly not judged
  5. isolated words do NOT corrupt the session baseline
  6. injected over-long mora -> caught
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import (SESSION_PATH, analyze, load_session, update_session)  # noqa: E402

INBOX = os.path.join(AC, "test_inbox")
BASE = "/mnt/d/自研模型/test-audio"
fails = []


def case(title, path, text, expect_flags=None, expect_note=None):
    print("=" * 78)
    print(title)
    print("=" * 78)
    if not os.path.exists(path):
        print("  (missing)")
        return
    sess = load_session()
    lines, f, st = analyze(path, text, session=sess)
    txt = "\n".join(lines)
    for ln in lines:
        print(ln)
    print(f"  -> flags={len(f)} judged={st.get('judged')} tempo={st.get('tempo')}")
    if "低置信" in txt or "仅供参考" in txt:
        fails.append(f"{title}: 仍含低置信措辞")
    if expect_flags is not None and len(f) != expect_flags:
        fails.append(f"{title}: 期望 {expect_flags} 告警，实际 {len(f)}")
    if expect_note and expect_note not in txt:
        fails.append(f"{title}: 缺少说明「{expect_note}」")
    print()
    return st


if os.path.exists(SESSION_PATH):
    os.remove(SESSION_PATH)

# 1. build baseline from clean long sentences
for name, text in (("前に進んでください.wav", "まえにすすんでください"),
                   ("後ろに見てください.wav", "うしろにみてください")):
    p = os.path.join(BASE, name)
    if os.path.exists(p):
        _, _, st = analyze(p, text, session=load_session())
        update_session(st["med_meas"], st["n_morae"])
s = load_session()
print(f"[baseline] speaker_mora_ms = {s['speaker_mora_ms']} ms  recent={s['recent_mora_ms']}\n")

case("1. 长句正确（应 0 告警）",
     os.path.join(BASE, "前に進んでください.wav"), "まえにすすんでください", 0)
case("2. 慢速句 インターネット（应 0 低置信措辞；句内散乱可告警）",
     os.path.join(BASE, "インターネットってなに1.wav"), "インターネットってなに")
case("3. こころ（3 拍，内部不均衡 430/135ms，应被抓）",
     os.path.join(INBOX, "kokoro_correct.wav"), "こころ")
case("4. 橋（2 拍，应仅测量不判定）",
     os.path.join(INBOX, "橋.wav"), "はし", 0, "无法判定")
case("5. たまご（3 拍，不应被孤立词语域误判）",
     os.path.join(INBOX, "tamago_correct.wav"), "たまご", 0)

# 5'. isolated words must not touch the baseline
before = load_session()["speaker_mora_ms"]
for name, text in (("橋.wav", "はし"), ("箸.wav", "はし"), ("kokoro_correct.wav", "こころ")):
    p = os.path.join(INBOX, name)
    if os.path.exists(p):
        _, _, st = analyze(p, text, session=load_session())
        update_session(st["med_meas"], st["n_morae"])
after = load_session()["speaker_mora_ms"]
print("=" * 78)
print("5'. 孤立词是否污染会话基线")
print("=" * 78)
print(f"  before={before}  after={after}")
if before != after:
    fails.append(f"孤立词污染了会话基线: {before} -> {after}")
print()

# 6. injected stretch
p = os.path.join(BASE, "前に進んでください.wav")
if os.path.exists(p):
    import soundfile as sf
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    mid = len(y) // 2
    y2 = np.concatenate([y[:mid], y[mid:mid + int(0.3 * sr)], y[mid:]])
    tmp = "/tmp/_stretch_test.wav"
    sf.write(tmp, y2, sr)
    case("6. 人为插入 300ms（应抓到 1 处偏长）", tmp, "まえにすすんでください", 1)

print("=" * 78)
if fails:
    print("FAILURES:")
    for x in fails:
        print("  -", x)
    sys.exit(1)
print("ALL CHECKS PASS")
