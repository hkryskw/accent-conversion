#!/usr/bin/env python3
"""Smoke test + timing for extract_speaker_profile.analyse on JVS passages."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
import jvs_prosody as jp  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402

spk = "jvs001"
base = os.path.join(jp.JVS, spk, "parallel100")
utts = sorted(jp.transcripts("parallel100"))[:3]
t0 = time.time()
for u in utts:
    wav = os.path.join(base, "wav24kHz16bit", f"{u}.wav")
    lab = os.path.join(base, "lab", "mon", f"{u}.lab")
    y, sr = ESP._load_wav(wav)
    spans = jp.read_mon(lab)
    tp, pv, vec, n = ESP.analyse(y, sr, spans)
    print(f"\n{u}: morae {n}  sr {sr}")
    print("  timbre:", {k: round(tp[k], 2) for k in ESP.TIMBRE_KEYS})
    print("  prosody:", {k: round(v, 3) for k, v in pv.items()})
    print("  vec finite:", bool(np.all(np.isfinite(vec))))
print(f"\nelapsed {time.time()-t0:.1f}s for {len(utts)} utts")
