#!/usr/bin/env python3
"""Cross-device degradation table, measured EXCLUSIVELY through judge().

Why this rewrite: the previous versions hand-rolled a semitone conversion on top of
`mora_f0_st`, which ALREADY returns semitones. That double conversion silently produced
two contradictory tables (clean 0.948 vs 0.911). Lesson: never re-derive units in a
diagnostic script -- call the production judge and let it own the conversion.

Output: for each degradation, r with gate off / on, delta-F0 correlation, outliers gated.
"""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from sentence_standard import judge  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
SPK = "jvs098"
OUT = os.path.join(AC, "dataset", "robustness")
os.makedirs(OUT, exist_ok=True)
tmpl = np.load(os.path.join(AC, "dataset", "jvs_sentence_std_100.npz"),
               allow_pickle=True)[UTT]
import json  # noqa: E402
meta = json.load(open(os.path.join(AC, "dataset", "jvs_sentence_std_100.json"),
                      encoding="utf-8"))
CONS = meta["sentences"][UTT]["downsteps"]
SRC = os.path.join(jp.JVS, SPK, "parallel100", "wav24kHz16bit", f"{UTT}.wav")
THR = 0.870


def read(p):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def rms(x):
    return float(np.sqrt((x.astype("float64") ** 2).mean()) + 1e-12)


def pink(n, rng):
    w = rng.standard_normal(n)
    sp = np.fft.rfft(w)
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if len(f) > 1 else 1.0
    out = np.fft.irfft(sp / np.sqrt(f), n)
    return out / (np.abs(out).max() + 1e-12)


def add_noise(y, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    nz = pink(len(y), rng)
    nz = nz * rms(y) / (rms(nz) * (10 ** (snr_db / 20.0)))
    return (y + nz).astype("float32")


def apply_reverb(y, sr, t60=0.45, seed=1):
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    n = int(sr * 0.6)
    t = np.arange(n) / sr
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / t60)
    h[0] = 1.0
    h = h / np.sqrt((h ** 2).sum())
    out = fftconvolve(y.astype("float64"), h)[:len(y)]
    return (out / (np.abs(out).max() + 1e-12) * np.abs(y).max()).astype("float32")


def ff(src, dst, af):
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src]
    if af:
        cmd += ["-filter:a", af]
    cmd += ["-ac", "1", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-300:])
    return dst


y0, sr = read(SRC)
cases = []
p = os.path.join(OUT, "clean.wav"); sf.write(p, y0, sr); cases.append(("clean (studio)", p))
for snr in (30, 20, 10, 5):
    p = os.path.join(OUT, f"snr{snr}.wav"); sf.write(p, add_noise(y0, snr), sr)
    cases.append((f"noise SNR {snr} dB", p))
p = os.path.join(OUT, "bandlimit.wav"); ff(SRC, p, "highpass=f=300,lowpass=f=3400")
cases.append(("band-limit 300-3400", p))
p = os.path.join(OUT, "hp180.wav"); ff(SRC, p, "highpass=f=180")
cases.append(("high-pass 180 Hz", p))
p = os.path.join(OUT, "reverb.wav"); sf.write(p, apply_reverb(y0, sr), sr)
cases.append(("reverb T60 0.45s", p))
for br in (64, 32):
    m4a = os.path.join(OUT, f"aac{br}.m4a")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", SRC, "-c:a", "aac",
                    "-b:a", f"{br}k", m4a], capture_output=True, text=True)
    p = os.path.join(OUT, f"aac{br}.wav"); ff(m4a, p, None)
    cases.append((f"AAC {br}kbps", p))
p = os.path.join(OUT, "quiet.wav"); sf.write(p, (y0 * 0.02).astype("float32"), sr)
cases.append(("level -34 dBFS", p))
p = os.path.join(OUT, "clip.wav"); sf.write(p, np.clip(y0 * 8.0, -0.5, 0.5).astype("float32"), sr)
cases.append(("hard clipping", p))

print(f"threshold {THR};  gate = max(3*MAD,12 st) + physical [-12,+15] st\n")
print(f"{'condition':22} {'r_raw':>7} {'r_gated':>8} {'ΔF0':>7} {'gated':>8} "
      f"{'verdict':>10}")
print("-" * 70)
for name, path in cases:
    prep = jp.prepare_learner_audio(path)
    v, _ = jp.contour_from_audio(prep, TEXT)
    if v is None or len(v) != len(tmpl):
        print(f"{name:22} mora mismatch")
        continue
    g = judge(v, tmpl, CONS, THR)
    r0 = judge(v, tmpl, CONS, THR, use_gate=False)
    verdict = ("refuse" if g.get("ok") is None
               else ("PASS" if g["ok"] else "FAIL"))
    print(f"{name:22} {r0.get('r', float('nan')):7.3f} "
          f"{g.get('r', float('nan')):8.3f} {g.get('delta_r', float('nan')):7.3f} "
          f"{str(g.get('n_outliers')) + '/' + str(g.get('n_total')):>8} {verdict:>10}")
