#!/usr/bin/env python3
"""Mora counting + how many local replacements stay natural.

Part 1: count the morae the learner actually produced vs what the text requires.
Part 2: replace k words of one sentence with TTS-rendered ones and measure the damage
        (timbre similarity and the worst spectral jump at a seam) for k = 1..3.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from align_phones import align  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

VOWELS = set("a i u e o".split())
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
OUT = os.path.join(AC, "baseline_outputs", "mora_capacity")
os.makedirs(OUT, exist_ok=True)


def morae(phones):
    """Standard mora segmentation: CV / N / cl / long vowel each count as one."""
    out, i = [], 0
    while i < len(phones):
        p = phones[i]
        if p in ("sil", "pau"):
            out.append((p, i))
            i += 1
        elif p in ("N", "cl"):
            out.append((p, i))
            i += 1
        elif p in VOWELS:
            out.append((p, i))
            i += 1
        else:
            # consonant + vowel (or syllabic consonant run)
            if i + 1 < len(phones) and (phones[i + 1] in VOWELS
                                        or phones[i + 1] in ("I", "U")):
                out.append((p + phones[i + 1], i))
                i += 2
            else:
                out.append((p, i))
                i += 1
    return [m for m in out if m[0] not in ("sil", "pau")]


CASES = [
    ("後ろに見てください.wav", "うしろにみてください"),
    ("後ろにみってください.wav", "うしろにみってください"),
    ("前に進んでください.wav", "まえにすすんでください"),
    ("インターネットってなに1.wav", "インターネットってなに"),
]


def part1():
    print("=== 1. mora count: produced vs required ===")
    print(f"{'file':32} {'target':>7} {'produced':>9} {'diff':>6}")
    for name, text in CASES:
        p = os.path.join("/mnt/d/自研模型/test-audio", name)
        if not os.path.exists(p):
            continue
        tgt = [q["phone"] for q in phones_from_text(text)]
        spans, _ = align(p, text, CTC)
        prod = [s["phone"] for s in spans if s["start"] is not None]
        mt, mp = len(morae(tgt)), len(morae(prod))
        print(f"{name:32} {mt:7d} {mp:9d} {mp-mt:+6d}")


def part2():
    print("\n=== 2. how many replacements stay natural ===")
    src = os.path.join(AC, "my_shadowing_16k", "s10.wav")
    tts = os.path.join(AC, "baseline_outputs", "tts_mid", "s10_correct.wav")
    text = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                          encoding="utf-8"))["s10.wav"]
    # one self-reference conversion of the TTS sentence into the learner's timbre
    svdir = os.path.join(OUT, "sv")
    os.makedirs(svdir, exist_ok=True)
    if not glob.glob(os.path.join(svdir, "*.wav")):
        subprocess.run(["/root/ac-env/bin/python", "inference.py", "--source", tts,
                        "--target", src, "--output", svdir, "--diffusion-steps", "30",
                        "--fp16", "True"], cwd="/mnt/d/自研模型/seed-vc",
                       capture_output=True, text=True)
    rep = sorted(glob.glob(os.path.join(svdir, "*.wav")))[-1]
    print(f"  reference conversion: {os.path.basename(rep)}")

    y_o, sr = sf.read(src, dtype="float32")
    y_r, sr2 = sf.read(rep, dtype="float32")
    if y_o.ndim > 1:
        y_o = y_o.mean(axis=1)
    if y_r.ndim > 1:
        y_r = y_r.mean(axis=1)
    if sr2 != sr:
        import librosa
        y_r = librosa.resample(y_r, orig_sr=sr2, target_sr=sr)

    sp_o, _ = align(src, text, CTC)
    sp_r, _ = align(rep, text, CTC)
    n = min(len(sp_o), len(sp_r))
    words = [i for i in range(n) if sp_o[i]["phone"] not in ("sil", "pau")
             and sp_r[i]["phone"] not in ("sil", "pau")]
    # group phones into chunks of two for a "word"-sized replacement
    chunks = [words[i:i + 3] for i in range(0, len(words), 3)][:4]

    def spectral_jump(y, t):
        a = int(max(0, (t - 0.02) * sr))
        b = int(min(len(y), (t + 0.02) * sr))
        if b - a < 128:
            return 0.0
        seg = y[a:b].astype("float64")
        n_fft = 512
        if len(seg) < n_fft:
            return 0.0
        s = np.abs(np.fft.rfft(seg[:n_fft] * np.hanning(n_fft))) + 1e-9
        s = 20 * np.log10(s)
        return float(np.max(np.abs(np.diff(s))))

    for k in (1, 2, 3, 4):
        sel = [c for c in chunks[:k] if c]
        out = y_o.copy()
        n_replaced = 0
        for ch in sel:
            t0, t1 = sp_o[ch[0]]["start"], sp_o[ch[-1]]["end"]
            r0, r1 = sp_r[ch[0]]["start"], sp_r[ch[-1]]["end"]
            if None in (t0, t1, r0, r1):
                continue
            seg = y_r[int(r0 * sr):int(r1 * sr)]
            a, b = int(t0 * sr), int(t1 * sr)
            if len(seg) < 32 or b - a < 32:
                continue
            # force the segment to exactly the original length for a fixed-time test
            seg = np.interp(np.linspace(0, 1, b - a), np.linspace(0, 1, len(seg)), seg)
            ro = float(np.sqrt(np.mean(y_o[a:b].astype("float64") ** 2)) + 1e-12)
            rs = float(np.sqrt(np.mean(seg.astype("float64") ** 2)) + 1e-12)
            seg = seg * (ro / rs)
            L = int(0.020 * sr)
            w = np.hanning(2 * L)[:L]
            ramp = np.concatenate([w, np.ones(max(0, len(seg) - 2 * L)), w[::-1]])
            ramp = ramp[: len(seg)]
            out[a:b] = out[a:b] * (1 - ramp) + seg * ramp
            n_replaced += 1
        p = os.path.join(OUT, f"k{k}.wav")
        sf.write(p, out, sr)
        # damage metrics
        changed = np.abs(out - y_o) > 1e-6
        frac = float(changed.mean())
        jumps = [spectral_jump(out, sp_o[c[0]]["start"]) for c in sel]
        print(f"  k={n_replaced}: replaced {frac*100:4.1f}% of samples, "
              f"worst spectral jump {max(jumps) if jumps else 0:.1f} dB -> {os.path.basename(p)}")
    print("\n  (for reference, a clean boundary in natural speech is < 15 dB)")


if __name__ == "__main__":
    part1()
    part2()
