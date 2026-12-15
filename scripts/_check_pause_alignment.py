#!/usr/bin/env python3
"""Is the 3.65-3.85 s window really a vowel, or a pause that the alignment put a mora on?

Print every alignment span over the region and the measured level inside each span. A span
tagged as a vowel that sits 25+ dB below the utterance is a misalignment: the repair then
resynthesises silence into a synthesized tone, which is exactly the "more noise" that was
reported.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
WAV = os.path.join(AC, "samples/long1/long13.wav")
y, sr = sf.read(WAV, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)

prep = jp.prepare_learner_audio(WAV)
spans, score = SR.align(prep, "".join(PARTS), SR.CKPT)
print(f"alignment score {score:.2f}, {len(spans)} spans")

def level(a, b):
    seg = y[int(a * sr):int(b * sr)]
    return 20 * np.log10(float(np.sqrt((seg ** 2).mean())) + 1e-12)

med = float(np.median([level(s["start"], s["end"]) for s in spans
                       if s.get("start") is not None and s.get("end") is not None]))
print(f"median span level {med:.1f} dBFS")
print(f"\n  spans from 3.2 to 4.4 s:")
for s in spans:
    if s.get("start") is None or s.get("end") is None:
        continue
    if s["end"] >= 3.2 and s["start"] <= 4.4:
        lv = level(s["start"], s["end"])
        tag = "VOWEL" if s["phone"] in SR.PITCH_PHONES else ""
        print(f"    {s['phone']:5} {s['start']:.3f}-{s['end']:.3f}  {lv:7.1f} dBFS "
              f"({lv-med:+5.1f} vs median) {tag}")

# how many vowel-like spans are >20 dB below the median span level?
quiet_vowels = []
for s in spans:
    if s.get("start") is None or s.get("end") is None:
        continue
    if s["phone"] in SR.PITCH_PHONES:
        lv = level(s["start"], s["end"])
        if lv < med - 20:
            quiet_vowels.append((s["phone"], round(s["start"], 3), round(s["end"], 3),
                                 round(lv, 1)))
print(f"\n  对齐判为元音但电平低于中位 20 dB 的 span: {len(quiet_vowels)}")
for q in quiet_vowels[:15]:
    print("   ", q)
