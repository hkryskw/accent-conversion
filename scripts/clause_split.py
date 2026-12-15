#!/usr/bin/env python3
"""Clause splitting from pause structure (no model training needed).

The phone alignment already marks pau/sil, so clause boundaries come for free: split at
any silent span longer than a threshold. Everything outside a clause stays untouched, so
merging afterwards is lossless by construction.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402

CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
CASES = [
    ("後ろに見てください.wav", "うしろにみてください"),
    ("後ろにみってください.wav", "うしろにみってください"),
    ("前に進んでください.wav", "まえにすすんでください"),
    ("インターネットってなに1.wav", "インターネットってなに"),
    ("s10.wav", "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。"),
]

MIN_GAP = 0.08          # seconds of silence that counts as a clause break


def clauses(spans, total):
    """Group phones into clauses separated by >= MIN_GAP of silence."""
    out, cur = [], []
    prev_end = 0.0
    for s in spans:
        if s["start"] is None:
            continue
        if s["phone"] in ("sil", "pau"):
            if s["end"] - s["start"] >= MIN_GAP:
                if cur:
                    out.append(cur)
                    cur = []
            prev_end = s["end"]
            continue
        if prev_end and s["start"] - prev_end >= MIN_GAP and cur:
            out.append(cur)
            cur = []
        cur.append(s)
        prev_end = s["end"]
    if cur:
        out.append(cur)
    return out


for name, text in CASES:
    p = os.path.join("/mnt/d/自研模型/test-audio", name)
    if not os.path.exists(p):
        p = os.path.join(AC, "my_shadowing_16k", name)
    if not os.path.exists(p):
        continue
    y, sr = sf.read(p, dtype="float32")
    dur = len(y) / sr
    spans, _ = align(p, text, CTC)
    cl = clauses(spans, dur)
    print(f"\n{name}  ({dur:.2f}s)  -> {len(cl)} clause(s)")
    for i, c in enumerate(cl):
        t0, t1 = c[0]["start"], c[-1]["end"]
        ph = " ".join(x["phone"] for x in c)
        print(f"  [{i}] {t0:5.2f}-{t1:5.2f}s ({t1-t0:4.2f}s) "
              f"{len(c):2d} phones: {ph}")
