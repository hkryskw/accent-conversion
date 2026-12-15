#!/usr/bin/env python3
"""Feasibility: how consistent are 100 native speakers on the SAME sentence?

This decides the user's proposal. If natives agree tightly per mora (after removing each
speaker's own pitch level), then "the standard" can be measured directly from JVS
parallel and anything outside the native spread is wrong. If they scatter widely, then
"judge everything not matching the standard as wrong" would condemn natives themselves,
and the tolerance has to be set from data, not assumed.

Uses lab/mon (monophone alignment shipped with JVS) so no aligner is needed.
"""
import os
import sys

import numpy as np
import parselmouth
import soundfile as sf

JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
SPK = [f"jvs{i:03d}" for i in range(1, 31)]        # 30 speakers is plenty for spread
UTT = "VOICEACTRESS100_001"
VOWELS = {"a", "i", "u", "e", "o", "I", "U", "N", "cl", "A", "E", "O"}
MORAFINAL = {"a", "i", "u", "e", "o", "I", "U", "N", "cl"}   # phonemes that end a mora


def read_mon(path):
    """[(start_s, end_s, phone)]. JVS ships seconds as decimal, HTK style uses 1e-7 ticks."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            p = ln.split()
            if len(p) < 3:
                continue
            if "." in p[0]:
                a, b = float(p[0]), float(p[1])
            else:
                a, b = int(p[0]) / 1e7, int(p[1]) / 1e7
            rows.append((a, b, p[2]))
    return rows


def mora_groups(rows):
    """Group phone spans into morae; returns [(mora_start, mora_end, phones)]."""
    groups, cur = [], []
    for a, b, ph in rows:
        if ph in ("sil", "pau", "sp"):
            continue
        cur.append((a, b, ph))
        if ph in MORAFINAL:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def mora_logf0(wav, groups):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=60, pitch_ceiling=500, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    out = []
    for g in groups:
        a, b = g[0][0], g[-1][1]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        if m.sum() >= 2:
            out.append(12 * np.log2(float(np.median(f0[m])) / 100.0))
        else:
            out.append(np.nan)
    return np.array(out)


# --- transcript + first speaker's monophone label, to sanity check the format -------
tr = {}
with open(os.path.join(JVS, "jvs001", "parallel100", "transcripts_utf8.txt"),
          encoding="utf-8") as f:
    for ln in f:
        if ":" in ln:
            k, v = ln.split(":", 1)
            tr[k.strip()] = v.strip()
text = tr.get(UTT, "?")
print(f"utterance: {UTT}\ntext: {text}\n")

lab0 = os.path.join(JVS, "jvs001", "parallel100", "lab", "mon", f"{UTT}.lab")
rows0 = read_mon(lab0)
print(f"lab format sample: {rows0[:4]}  (n={len(rows0)})")
groups0 = mora_groups(rows0)
print(f"morae from lab: {len(groups0)}")
print(f"first morae phones: {[[p for _, _, p in g] for g in groups0[:6]]}\n")

# --- collect per-speaker contours ------------------------------------------------
curves, used = [], []
for s in SPK:
    wav = os.path.join(JVS, s, "parallel100", "wav24kHz16bit", f"{UTT}.wav")
    lab = os.path.join(JVS, s, "parallel100", "lab", "mon", f"{UTT}.lab")
    if not (os.path.exists(wav) and os.path.exists(lab)):
        continue
    g = mora_groups(read_mon(lab))
    if len(g) != len(groups0):
        continue                      # alignment must agree mora-for-mora
    v = mora_logf0(wav, g)
    if np.isnan(v).mean() > 0.5:
        continue
    curves.append(v)
    used.append(s)

C = np.array(curves)
print(f"speakers used: {len(used)} ({used[0]}..{used[-1]})")
print(f"morae: {C.shape[1]}\n")

# Remove each speaker's own offset only. Deliberately NOT removing a per-speaker linear
# trend: declination is part of the target, and removing it would hide a real accent
# difference (a downstep IS a local trend change).
C0 = C - np.nanmean(C, axis=1, keepdims=True)

med = np.nanmedian(C0, axis=0)
sd = np.nanstd(C0, axis=0)
iqr = np.nanpercentile(C0, 75, axis=0) - np.nanpercentile(C0, 25, axis=0)

print(f"{'#':>3} {'phones':16} {'median_st':>9} {'sd_st':>7} {'iqr_st':>7}")
for i, g in enumerate(groups0):
    ph = "".join(p for _, _, p in g)[:14]
    print(f"{i:3d} {ph:16} {med[i]:+9.2f} {sd[i]:7.2f} {iqr[i]:7.2f}")

print()
print(f"mean per-mora SD  = {np.nanmean(sd):.2f} st")
print(f"mean per-mora IQR = {np.nanmean(iqr):.2f} st")
# How far can ONE native be from the native median? That is the false-positive budget.
dev = np.abs(C0 - med)
print(f"native deviation from native median: "
      f"median {np.nanmedian(dev):.2f} st, p90 {np.nanpercentile(dev, 90):.2f} st, "
      f"max {np.nanmax(dev):.2f} st")
for k in (1.0, 1.5, 2.0, 2.5):
    frac = float((dev > k).mean())
    print(f"  native morae deviating > {k:.1f} st from native median: {frac*100:5.1f}%")

np.save("/tmp/jvs_consistency.npy", C0)
print("\nsaved /tmp/jvs_consistency.npy")
