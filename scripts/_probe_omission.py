#!/usr/bin/env python3
"""The learner omitted など. Does the phoneme-level detector catch an omission?

take3 was recorded without など (the learner says so, and Whisper also heard nothing there).
Nothing so far flagged it, because:
  * forced alignment stretches the 40-mora target over 38-mora audio and always reports
    "40/40" (already documented trap), and
  * the accent checker only compares pitch shape.

So run the actual mora-error detector: target text vs ASR word timings.
"""
import json
import os
import subprocess
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from phase2_mora import detect, target_morae  # noqa: E402

UTT = "VOICEACTRESS100_003"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

TEXT = jp.transcripts()[UTT]
WAV = os.path.join(AC, "samples", "VOICEACTRESS100_003_standard_take3.wav")
prep = jp.prepare_learner_audio(WAV)

out = os.path.join(AC, "test_inbox", "out", "_work", "_omission_asr.json")
if os.path.exists(out):
    os.remove(out)
subprocess.run(["/root/mlenv/bin/python",
                os.path.join(AC, "scripts", "asr_words_cli.py"), out, prep],
               capture_output=True, text=True)
d = json.load(open(out, encoding="utf-8"))
v = list(d.values())[0]
words = v.get("words", [])
print(f"目标文本: {TEXT}")
print(f"ASR 听到: {v.get('text')}")
print(f"目标拍数: {len(target_morae(TEXT))}\n")

_, errors, tgt, act = detect(TEXT, words)
print(f"目标 morae = {len(tgt)}  ASR morae = {len(act)}  差异 = {len(errors)} 处\n")
print(f"target: {tgt}")
print(f"heard : {[a[0] for a in act]}\n")
if not errors:
    print(">>> 未检出任何错误 —— 漏读被 ASR 自身也漏掉，静默通过")
for e in errors:
    print(f"  [{e['type']:8}] 期望「{e['expected'] or '-'}」 实际「{e['heard'] or '-'}」 "
          f"@ {e['time'][0]}-{e['time'][1]}s")
