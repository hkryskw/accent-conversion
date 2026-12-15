#!/usr/bin/env python3
"""Pitch-accent check against the STANDARD accent (pyopenjtalk), not the file names.

Fixes two bugs:
  * HTS field 'A' was parsed with the wrong separator -> nucleus was always None
  * mora grouping rejected 2-mora words (needed >=3 voiced morae)

Verdict per file: does the observed downstep position match the standard nucleus?
"""
import os
import re
import sys

import numpy as np
import parselmouth
import pyopenjtalk
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402

CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
INBOX = os.path.join(AC, "test_inbox")
VOWELS = set("a i u e o I U".split())

CASES = [
    ("kokoro_correct.wav", "こころ"), ("kokoro_error.wav", "こころ"),
    ("tamago_correct.wav", "たまご"), ("tamago_error.wav", "たまご"),
    ("imouto_correct.wav", "いもうと"), ("imouto_error.wav", "いもうと"),
    ("橋.wav", "はし"), ("箸.wav", "はし"),
]


def standard_nucleus(text):
    """Return (mora_count, nucleus_mora_index_1based or 0 for heiban)."""
    labels = pyopenjtalk.extract_fullcontext(text)
    a1s, phones = [], []
    for lab in labels:
        m = re.search(r"A:(-?\d+|xx)\+", lab)
        a = int(m.group(1)) if (m and m.group(1) != "xx") else None
        # phone part is the first field, e.g. "sil-h+a=sh"
        first = lab.split("/")[0]
        ph = first.split("+")[0].split("-")[-1]
        a1s.append(a)
        phones.append(ph)
    # drop boundary sil/pau labels
    keep = [i for i, p in enumerate(phones) if p not in ("sil", "pau", "xx", "")]
    n_mora = len(keep)
    nuc = 0
    for pos, i in enumerate(keep, start=1):
        if a1s[i] == 0:
            nuc = pos
            break
    return n_mora, nuc


def mora_f0(path, text):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(path, text, CTC)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=350, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    groups, cur = [], []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        cur.append(s)
        if s["phone"] in VOWELS or s["phone"] in ("N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    hz = []
    for g in groups:
        a, b = g[0]["start"], g[-1]["end"]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        hz.append(float(np.median(f0[m])) if m.sum() >= 2 else np.nan)
    return np.array(hz)


print(f"{'file':22} {'标准核':>6} {'实测降点':>8} {'降幅st':>8}  判定")
for name, text in CASES:
    p = os.path.join(INBOX, name)
    if not os.path.exists(p):
        continue
    n_mora, nuc = standard_nucleus(text)
    hz = mora_f0(p, text)
    ok = ~np.isnan(hz)
    if ok.sum() < 2:
        print(f"{name:22} voiced morae too few ({ok.sum()})")
        continue
    st = 12 * np.log2(hz[ok] / 100.0)
    idx = np.arange(len(st))
    res = st - np.polyval(np.polyfit(idx, st, 1), idx) if len(st) >= 2 else st
    d = np.diff(res)
    k_obs = int(np.argmin(d)) + 1 if len(d) else 0     # 1-based mora before the drop
    drop = float(d[np.argmin(d)]) if len(d) else 0.0
    # expected drop position: nucleus k means the drop happens after mora k;
    # heiban (nuc = 0) means no drop inside the word
    if nuc == 0:
        verdict = "OK(平板,不应有下降)" if drop > -1.0 else "WRONG(多了一个下降)"
    else:
        verdict = "OK" if (k_obs == nuc and drop <= -1.0) else f"WRONG(应在第{nuc}拍后降)"
    print(f"{name:22} {nuc:6d} {k_obs:8d} {drop:+8.2f}  {verdict}")


def mora_label(k):
    return f"第{k}拍后"
