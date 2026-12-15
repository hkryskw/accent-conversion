#!/usr/bin/env python3
"""Diagnose one time window before cutting it: is there really no voice there?

Cutting a segment that contains speech would destroy the take, so measure before editing:
level, spectral content, F0 presence, and which morae bracket the window.
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))

SRC = os.path.join(AC, "samples", "AB_gate2", "raw.wav")
T0, T1 = 2.45, 3.23

y, sr = sf.read(SRC, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
a, b = int(T0 * sr), int(T1 * sr)
seg = y[a:b]
print(f"file {os.path.basename(SRC)}  {len(y)/sr:.2f}s  sr={sr}")
print(f"window {T0}-{T1}s  length {len(seg)/sr:.3f}s")


def db(x):
    return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)


print(f"\n  电平: 整段 RMS {db(y):.1f} dBFS, 窗口 RMS {db(seg):.1f} dBFS, "
      f"窗口峰值 {np.abs(seg).max():.5f} ({20*np.log10(np.abs(seg).max()+1e-12):.1f} dBFS)")
print(f"  窗口占整段能量: {(seg**2).sum()/ (y**2).sum()*100:.2f}%")

# per 50 ms envelope inside the window
hop = int(sr * 0.05)
n = len(seg) // hop
if n:
    fr = np.sqrt((seg[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    print("\n  50ms 包络 (dBFS):")
    line = []
    for i, v in enumerate(fr):
        line.append(f"{T0 + i*0.05:.2f}s:{20*np.log10(v+1e-12):6.1f}")
        if len(line) == 4:
            print("    " + "  ".join(line))
            line = []
    if line:
        print("    " + "  ".join(line))

# voicing
f0, t = pw.harvest(seg, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
pos = f0 > 0
print(f"\n  窗口内有声帧: {pos.sum()}/{len(f0)} ({pos.mean()*100:.1f}%)")
if pos.any():
    print(f"    有声帧 F0 范围 {f0[pos].min():.0f}-{f0[pos].max():.0f} Hz  "
          f"中位 {np.median(f0[pos]):.0f} Hz")
    # a stray voiced frame is not speech; check whether it spans a long run
    runs, cur = [], 0
    for v in pos:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    print(f"    最长连续有声段 {max(runs)*5} ms  (语音通常 > 100 ms)")

# spectrum balance
S = np.abs(np.fft.rfft(seg)) ** 2
f = np.fft.rfftfreq(len(seg), 1 / sr)
tot = S.sum() + 1e-30
for lo, hi in ((20, 80), (80, 300), (300, 1000), (1000, 4000), (4000, 16000)):
    m = (f >= lo) & (f < hi)
    print(f"    {lo}-{hi} Hz: {S[m].sum()/tot*100:5.1f}%")

# which morae bracket the window
csv = os.path.join(AC, "samples", "pipeline_stages", "003_take1", "02_mora_table.csv")
if os.path.exists(csv):
    print("\n  相邻拍（来自 02_mora_table.csv）:")
    prev_end, next_start = None, None
    with open(csv, encoding="utf-8") as fh:
        next(fh)
        for ln in fh:
            p = ln.strip().split(",")
            if len(p) < 3 or not p[1] or not p[2]:
                continue
            s, e = float(p[1]), float(p[2])
            if e <= T0 + 1e-6:
                prev_end = (p[0], s, e)
            if next_start is None and s >= T1 - 1e-6:
                next_start = (p[0], s, e)
    print(f"    窗口前: 第 {prev_end[0]} 拍 结束于 {prev_end[2]:.3f}s"
          if prev_end else "    窗口前: 无")
    print(f"    窗口后: 第 {next_start[0]} 拍 起始于 {next_start[1]:.3f}s"
          if next_start else "    窗口后: 无")
