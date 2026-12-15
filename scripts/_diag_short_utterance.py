#!/usr/bin/env python3
"""Why did 橋 start flagging after the baseline was introduced? Look at the numbers.

Hypothesis: isolated-word elicitation is systematically slower than connected speech
(375 ms/mora vs 142 ms/mora here), so a baseline learned from sentences does not transfer
to a 2-mora isolated word. Decide from the data whether short utterances should be judged
at all.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import analyze, load_session  # noqa: E402

INBOX = os.path.join(AC, "test_inbox")
BASE = "/mnt/d/自研模型/test-audio"
sess = load_session()
spk = sess.get("speaker_mora_ms")
print(f"session speaker_mora_ms = {spk}\n")

CASES = [(os.path.join(INBOX, "橋.wav"), "はし", "isolated 2 morae"),
         (os.path.join(INBOX, "箸.wav"), "はし", "isolated 2 morae"),
         (os.path.join(INBOX, "kokoro_correct.wav"), "こころ", "isolated 3 morae"),
         (os.path.join(INBOX, "tamago_correct.wav"), "たまご", "isolated 3 morae"),
         (os.path.join(BASE, "前に進んでください.wav"), "まえにすすんでください", "sentence 11"),
         (os.path.join(INBOX, "massugu-test.wav"), "まっすぐ前に進んでください", "sentence 15")]

for p, text, note in CASES:
    if not os.path.exists(p):
        continue
    print("=" * 76)
    lines, f, st = analyze(p, text, speaker_mora_ms=spk)
    print(f"{os.path.basename(p):28} {note}  n={st.get('n_morae')}  "
          f"med={st.get('med_meas')}ms  bl={st.get('baseline_ms')}ms  tempo={st.get('tempo')}")
    for ln in lines:
        print("  " + ln)
