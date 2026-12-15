#!/usr/bin/env python3
"""Pitch-preserving tempo normalisation. No model involved.

This is what a video player's speed control does (bilibili/YouTube): the waveform is
time-stretched, the spectral envelope is kept, so pitch and timbre do not move.

Which engine, and why it matters
--------------------------------
The default is ffmpeg's `atempo` (WSOLA-style), NOT `rubberband`. Decided by listening:
on the user's own repaired take at 1.425x, rubberband was described as "sounds like two
people talking / reverb", while atempo was "perfect". Spectral flatness of the voiced part
ranked them identically (atempo 0.01820 < rubberband 0.02045), which is the one time this
session that an objective number agreed with the ear.
`rubberband` remains available via `method="rubberband"`.

Why tempo change and not naive resampling
-----------------------------------------
Resampling to change duration also changes pitch (that is how tape-speed tricks work).
These filters decouple the two: they change the phase advance rate while re-synthesising
the same instantaneous frequency, so F0 is preserved. `self_test()` measures this
rather than assuming it.

Important caveat about what this does NOT do
--------------------------------------------
Stretching to the target tempo removes ONE global scalar from the learner's phone
durations. The mora-duration checker already removes one global scalar by dividing per
mora ratios by the sentence median. So tempo alignment alone cannot fix a sentence whose
individual morae scatter (インターネット measures 0.40x to 2.73x). Use `compare()` to see
whether a given file actually benefits before trusting the aligned version.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf


def _ffmpeg(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def has_rubberband():
    r = _ffmpeg(["ffmpeg", "-hide_banner", "-filters"])
    return "rubberband" in (r.stdout or "")


def stretch_rate(src, dst, rate, sr=None, method="auto"):
    """Change duration by factor 1/rate, keeping pitch. rate>1 = faster/shorter.

    method:
      "auto" (default) -> atempo. Chosen by listening test, not by preference: on the same
             repaired audio at 1.425x, rubberband's phase-vocoder phasiness was heard as
             "two people talking / reverb", while atempo (WSOLA-style) was called "perfect".
             Spectral flatness of the voiced part ranked them the same way -- atempo 0.01820
             vs rubberband 0.02045 -- the one case this session where an objective number
             agreed with the ear. atempo handles 0.5-2.0 per instance and is chained beyond.
      "rubberband" -> kept for material where it may win (it is better for music).
    """
    rate = float(rate)
    if not (0.25 <= rate <= 4.0):
        raise ValueError(f"rate {rate} outside the sane range 0.25-4.0")
    if abs(rate - 1.0) < 1e-3:
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
        return dst

    if method == "rubberband" and has_rubberband():
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src,
               "-filter:a", f"rubberband=tempo={rate:.6f}:pitch=1.0:pitchq=quality",
               "-ac", "1"]
    else:
        # atempo preserves pitch; chain instances to exceed its 0.5-2.0 range
        parts, left = [], rate
        while left > 2.0:
            parts.append("atempo=2.0")
            left /= 2.0
        while left < 0.5:
            parts.append("atempo=0.5")
            left /= 0.5
        parts.append(f"atempo={left:.6f}")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src,
               "-filter:a", ",".join(parts), "-ac", "1"]
    if sr:
        cmd += ["-ar", str(sr)]
    cmd.append(dst)
    r = _ffmpeg(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-500:]}")
    return dst


def stretch_to(src, dst, target_sec, sr=None):
    """Stretch so the result lasts target_sec (pitch preserved)."""
    d = float(sf.info(src).duration)
    if target_sec <= 0.05 or d <= 0.05:
        return dst
    return stretch_rate(src, dst, d / float(target_sec), sr=sr)


def median_f0(path, floor=70.0, ceiling=400.0):
    """Median F0 of voiced frames (Hz), via parselmouth (Praat)."""
    import parselmouth
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=floor, pitch_ceiling=ceiling, time_step=0.005)
    f0 = p.selected_array["frequency"]
    f0 = f0[f0 > 0]
    return float(np.median(f0)) if len(f0) else float("nan")


def dominant_freq(path):
    """Dominant frequency of a (near-)periodic signal, by FFT."""
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[len(y) // 4: 3 * len(y) // 4]
    if len(seg) < 256:
        seg = y
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    return float(np.fft.rfftfreq(len(seg), 1 / sr)[int(np.argmax(sp))])


def self_test(src=None, workdir="/tmp"):
    """Prove pitch is preserved.

    A synthetic tone is the decisive test: its frequency is known exactly, so an FFT
    settles the question without any pitch-tracker heuristics. A speech file is also
    measured, but read that line with care -- see self_test() note.

    Measured lesson (2026-12-14): on real speech the *tracker* drifts (parselmouth
    reports +2.9 st at 2x) even though the filter is exact on a tone (0.00 st at 2x).
    So: measure F0 on the ORIGINAL audio, never on heavily tempo-compressed audio.
    """
    import tempfile
    os.makedirs(workdir, exist_ok=True)
    sr = 44100
    tone_src = os.path.join(workdir, "_tone_src.wav")
    t = np.arange(int(sr * 2.0)) / sr
    sf.write(tone_src, (0.3 * np.sin(2 * np.pi * 200.0 * t)).astype("float32"), sr)
    f_true = dominant_freq(tone_src)

    rows = []
    for rate in (0.5, 0.75, 1.0, 1.5, 2.0):
        out = os.path.join(workdir, f"_tone_{rate}.wav")
        stretch_rate(tone_src, out, rate)
        f = dominant_freq(out)
        d1 = float(sf.info(out).duration)
        rows.append({"kind": "tone", "rate": rate, "dur_after": d1,
                     "freq": f, "f0_semitones": 12 * np.log2(f / f_true)})
        os.remove(out)

    if src and os.path.exists(src):
        f0_0 = median_f0(src)
        for rate in (0.5, 1.0, 1.5, 2.0):
            out = os.path.join(workdir, f"_sp_{rate}.wav")
            stretch_rate(src, out, rate)
            f0_1 = median_f0(out)
            rows.append({"kind": "speech", "rate": rate,
                         "dur_after": float(sf.info(out).duration),
                         "freq": f0_1,
                         "f0_semitones": 12 * np.log2(f0_1 / f0_0) if f0_0 > 0 else np.nan})
            os.remove(out)
    os.remove(tone_src)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--target-sec", type=float)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        src = a.src or "/mnt/d/自研模型/test-audio/前に進んでください.wav"
        print(f"rubberband available: {has_rubberband()}")
        print("tone = synthetic 200 Hz sine (decisive);  speech = median F0 (tracker "
              "drifts, see note)\n")
        print(f"{'kind':>7} {'rate':>5} {'dur_after':>10} {'freq/F0':>9} {'Δst':>8}")
        worst = 0.0
        for r in self_test(src):
            drift = r["f0_semitones"]
            if r["kind"] == "tone":
                worst = max(worst, abs(drift) if np.isfinite(drift) else 0.0)
            print(f"{r['kind']:>7} {r['rate']:5.2f} {r['dur_after']:10.3f} "
                  f"{r['freq']:9.2f} {drift:+8.3f}")
        ok = worst < 0.25
        print(f"\ntone pitch drift max |Δ| = {worst:.3f} st -> "
              f"{'PASS (pitch preserved)' if ok else 'FAIL'}")
        return 0 if ok else 1

    if not a.src or not a.dst:
        ap.error("need --src and --dst (or --self-test)")
    if a.rate is not None:
        stretch_rate(a.src, a.dst, a.rate)
    elif a.target_sec is not None:
        stretch_to(a.src, a.dst, a.target_sec)
    else:
        ap.error("need --rate or --target-sec")
    print(f"{a.dst}  {sf.info(a.dst).duration:.3f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
