#!/usr/bin/env python3
"""Why did a real take score worse than a deliberately flattened one?

Red flags from the first run:
  * CTC alignment score -126 / -170, against -6..-14 for JVS speakers
  * the flat version scored HIGHER than the standard version, which is backwards
  * the "largest fall" landed at mora 1

So: verify what was actually said (ASR), then inspect the aligned boundaries and the
raw per-mora F0. A bad alignment produces a garbage contour, and forcing the target text
onto mismatched audio still yields the right mora COUNT (the count proves nothing), which
is exactly how this can look plausible while being wrong.
"""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
D = os.path.join(AC, "samples")
FILES = ["VOICEACTRESS100_003_standard.wav", "VOICEACTRESS100_003_flat.wav",
         "VOICEACTRESS100_003_jvs098_normal.wav" if False else None]

print(f"target text: {TEXT}")
print(f"target phones: {[p['phone'] for p in phones_from_text(TEXT)]}\n")

for fn in ("VOICEACTRESS100_003_standard.wav", "VOICEACTRESS100_003_flat.wav"):
    p = jp.prepare_learner_audio(os.path.join(D, fn))
    y, sr = sf.read(p, dtype="float32")
    print("=" * 78)
    print(f"{fn}   prepared dur={len(y)/sr:.2f}s sr={sr} "
          f"peak={np.abs(y).max():.3f}")
    dur_db = np.abs(y)

    # --- what does ASR think was said? -----------------------------------------
    out_json = os.path.join(AC, "test_inbox", "out", "_work", f"_diag_{fn}.json")
    subprocess.run(["/root/mlenv/bin/python",
                    os.path.join(AC, "scripts", "asr_words_cli.py"),
                    out_json, p], capture_output=True, text=True)
    if os.path.exists(out_json):
        import json
        d = json.load(open(out_json, encoding="utf-8"))
        for k, v in d.items():
            print(f"  ASR 说: {v.get('text')!r}")
            print(f"  ASR 词: {[w['word'] for w in v.get('words', [])]}")

    # --- alignment: boundaries and confidence ----------------------------------
    spans, score = align(p, TEXT)
    print(f"  CTC score = {score:.2f}")
    phones = [s["phone"] for s in spans]
    starts = [s["start"] for s in spans]
    ends = [s["end"] for s in spans]
    durs = [(b - a) * 1000 if (a is not None and b is not None) else float("nan")
            for a, b in zip(starts, ends)]
    print(f"  n_phones={len(phones)}")
    print("  " + " ".join(f"{ph}:{d:.0f}" for ph, d in zip(phones, durs)))

    # --- raw per-mora F0 ------------------------------------------------------
    triples = [(s["start"], s["end"], s["phone"]) for s in spans if s["start"] is not None]
    groups = jp.group_morae(triples)
    print(f"  n_morae={len(groups)}")
    v = jp.mora_f0_st(p, groups)
    print("  per-mora F0 (st):")
    for i, (g, st) in enumerate(zip(groups, v)):
        ph = "".join(x[2] for x in g)
        d = (g[-1][1] - g[0][0]) * 1000
        print(f"    {i+1:2d} {ph:6} {d:6.0f}ms  {st:+6.2f} st")

    # --- energy: is there a long leading silence eating the first mora? --------
    env = np.abs(y)
    thr = env.max() * 0.02
    first = int(np.argmax(env > thr)) / sr
    last = (len(env) - int(np.argmax(env[::-1] > thr))) / sr
    print(f"  energy span: {first:.2f}s .. {last:.2f}s (file {len(y)/sr:.2f}s)")
