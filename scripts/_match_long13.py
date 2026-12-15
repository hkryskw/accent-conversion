#!/usr/bin/env python3
"""Vectorise the 26 s take and match it against the 97-speaker style library.

No threshold: we only need the nearest narrator. Then we repair using that narrator's
style targets (pitch span / declination / speech rate) instead of the speaker-averaged
standard.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import extract_speaker_profile as ESP  # noqa: E402
from extract_speaker_profile import match  # noqa: E402

WAV = os.path.join(AC, "samples/long1/long13.wav")
TEXT = ("既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
        "左側の追加書類受付へお進みください。"
        "前回の受付票と追加の書類を係員へお渡しください。")
OUT = os.path.join(AC, "samples/long1/profile_long13.json")

if __name__ == "__main__":
    match(WAV, TEXT, os.path.join(AC, "dataset", "jvs100_style_vectors.npz"), OUT)
