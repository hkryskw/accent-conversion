#!/usr/bin/env python3
"""Where does the extraction time go? F0 twice? formant burg? harmonicity?"""
import os
import sys
import time

import numpy as np
import parselmouth
import pyworld as pw
import soundfile as sf

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
import jvs_prosody as jp  # noqa: E402

spk = "jvs001"
u = "VOICEACTRESS100_001"
wav = f"/mnt/d/自研模型/jvs_ver1/jvs_ver1/{spk}/parallel100/wav24kHz16bit/{u}.wav"
y, sr = sf.read(wav, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
print(f"duration {len(y)/sr:.2f}s")

def t(label, fn):
    t0 = time.time()
    r = fn()
    print(f"  {label:24} {time.time()-t0:6.2f}s")
    return r

f0 = t("harvest", lambda: pw.harvest(y, sr, f0_floor=65.0, f0_ceil=500.0, frame_period=5.0))
snd = parselmouth.Sound(y, sampling_frequency=sr)
fm = t("to_formant_burg", lambda: snd.to_formant_burg(max_number_of_formants=5,
                                                      maximum_formant=5000, time_step=0.01))
hn = t("to_harmonicity", lambda: snd.to_harmonicity(time_step=0.01))
t("pitch (parselmouth)", lambda: snd.to_pitch(pitch_floor=60, pitch_ceiling=600, time_step=0.005))
