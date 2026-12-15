#!/usr/bin/env python3
"""Decisive test: does the tempo filter actually preserve pitch?

A synthetic tone has an exactly known frequency, so an FFT decides the question without
any pitch-tracker heuristics. Compares rubberband vs atempo at several rates.
"""
import os
import subprocess

import numpy as np
import soundfile as sf

TMP = "/tmp/_tone"
os.makedirs(TMP, exist_ok=True)
SR = 44100


def make_tone(path, f0=200.0, sec=2.0):
    t = np.arange(int(SR * sec)) / SR
    y = 0.3 * np.sin(2 * np.pi * f0 * t)
    sf.write(path, y.astype("float32"), SR)
    return path


def dominant_freq(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # take the middle, avoid edge transients
    n = len(y)
    seg = y[n // 4: 3 * n // 4]
    w = np.hanning(len(seg))
    sp = np.abs(np.fft.rfft(seg * w))
    freqs = np.fft.rfftfreq(len(seg), 1 / sr)
    return float(freqs[int(np.argmax(sp))])


def filt(src, dst, af):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-filter:a", af,
                        "-ac", "1", dst], capture_output=True, text=True)
    if r.returncode != 0:
        return f"ERR {r.stderr.strip()[:160]}"
    return dst


src = make_tone(os.path.join(TMP, "tone.wav"))
f_true = dominant_freq(src)
print(f"source tone: measured {f_true:.1f} Hz  dur={sf.info(src).duration:.3f}s\n")

print("=== supported rubberband options ===")
r = subprocess.run(["ffmpeg", "-hide_banner", "-h", "filter=rubberband"],
                   capture_output=True, text=True)
for ln in (r.stdout or "").splitlines():
    if "=" in ln and not ln.strip().startswith("This"):
        print("  " + ln.strip())

CASES = {
    "rubberband(tempo,pitch=1)": "rubberband=tempo={r}:pitch=1.0",
    "rubberband(formant=preserved)":
        "rubberband=tempo={r}:pitch=1.0:formant=preserved",
    "atempo": "atempo={a}",
}

print()
print(f"{'filter':32} {'rate':>5} {'dur_ratio':>10} {'freq':>8} {'Δst':>8}")
for name, tpl in CASES.items():
    for rate in (0.5, 1.5, 2.0):
        # atempo only accepts 0.5..2.0 inclusive
        a = min(max(rate, 0.5), 2.0)
        af = tpl.format(r=rate, a=a)
        out = os.path.join(TMP, f"o_{abs(hash(af))}.wav")
        res = filt(src, out, af)
        if isinstance(res, str) and res.startswith("ERR"):
            print(f"{name:32} {rate:5.2f}  {res}")
            continue
        d = sf.info(out).duration / sf.info(src).duration
        f = dominant_freq(out)
        st = 12 * np.log2(f / f_true)
        mark = "  <-- PITCH CHANGED" if abs(st) > 0.25 else ""
        print(f"{name:32} {rate:5.2f} {d:10.3f} {f:8.1f} {st:+8.3f}{mark}")
