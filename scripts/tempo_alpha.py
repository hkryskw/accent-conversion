#!/usr/bin/env python3
"""Tempo proximity ceiling.

The speed-up is not an all-or-nothing pull to native tempo. We interpolate in the LOG
domain between the learner's duration and the target duration:

    target = learn^(1-alpha) * native^alpha        (alpha in [0,1])

alpha=0 keeps the learner exactly, alpha=1 matches the target, and intermediate values
give a smooth, bounded distribution of adjustments. Both directions are handled
(slower learner -> sped up, faster learner -> slowed down).

Only SPEECH segments are stretched; pauses keep their length, so it never sounds
rushed by squeezing the gaps.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
MLENV = "/root/mlenv/bin/python"


def asr_words(wav, out_json):
    subprocess.run([MLENV, os.path.join(SCRIPTS, "asr_words_cli.py"), out_json, wav],
                   capture_output=True, text=True)
    data = json.load(open(out_json, encoding="utf-8"))
    return list(data.values())[0]["words"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--native-sec", type=float, required=True,
                    help="target (native) duration for this utterance")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words-json", default=None, help="reuse timings if provided")
    args = ap.parse_args()

    y, sr = sf.read(args.wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    learn = len(y) / sr
    target = (learn ** (1 - args.alpha)) * (args.native_sec ** args.alpha)
    print(f"learner {learn:.2f}s  native {args.native_sec:.2f}s  alpha {args.alpha}"
          f"  -> target {target:.2f}s")

    wj = args.words_json or (args.out + ".words.json")
    if os.path.exists(wj):
        words = json.load(open(wj, encoding="utf-8"))
        if isinstance(words, dict):
            words = list(words.values())[0].get("words") if "words" in str(words)[:200] \
                else list(words.values())[0]
        if words and isinstance(words[0], dict) and "text" in words[0]:
            words = words[0]["words"]
    else:
        words = asr_words(args.wav, wj)

    # speech spans
    total = learn
    iv = [(max(0.0, w["start"] - 0.03), min(total, w["end"] + 0.03)) for w in words]
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    speech = sum(b - a for a, b in merged)
    pauses = total - speech
    want = max(target - pauses, 0.3 * speech)
    ratio = float(np.clip(speech / want, 0.75, 1.6))
    print(f"speech {speech:.2f}s + pauses {pauses:.2f}s -> speech ratio {ratio:.3f}")

    parts, cursor = [], 0
    for a, b in merged:
        i0, i1 = int(a * sr), int(b * sr)
        if i0 > cursor:
            parts.append(y[cursor:i0])
        seg = y[i0:i1]
        if len(seg) > 64 and abs(ratio - 1.0) > 0.01:
            seg = _stretch(seg, sr, ratio)
        parts.append(seg)
        cursor = i1
    if cursor < len(y):
        parts.append(y[cursor:])
    z = np.concatenate(parts) if parts else y
    sf.write(args.out, z, sr)
    print(f"out {len(z)/sr:.2f}s -> {args.out}")


def _stretch(y, sr, ratio):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
        sf.write(a, y, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a, "-filter:a",
                        f"rubberband=tempo={ratio:.6f}:pitch=1.0:formant=preserved"
                        f":window=long:smoothing=on", b], check=True)
        out, _ = sf.read(b, dtype="float32")
    return out


if __name__ == "__main__":
    main()
