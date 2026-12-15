#!/usr/bin/env python3
"""Speech-only tempo normalisation.

Compressing the whole file also squeezes the pauses, which is what makes a 1.3x
speed-up sound rushed and artificial. Here only the SPEECH segments (from the ASR
word timings) are time-stretched; pauses keep their natural length.

    target_total = speech' + pauses   ->   speech' = target_total - pauses
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def stretch_ffmpeg(y, sr, ratio):
    """rubberband time-stretch (pitch preserved); ratio<1 = shorter."""
    if abs(ratio - 1.0) < 0.01:
        return y
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.wav")
        b = os.path.join(td, "b.wav")
        sf.write(a, y, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a, "-filter:a",
                        f"rubberband=tempo={ratio:.6f}:pitch=1.0:formant=preserved"
                        f":window=long:smoothing=on", b], check=True)
        out, _ = sf.read(b, dtype="float32")
    return out


def speech_spans(words, total_dur, pad=0.03):
    """Merge ASR words into contiguous speech runs."""
    iv = [(max(0.0, w["start"] - pad), min(total_dur, w["end"] + pad)) for w in words]
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--words", required=True, help="json: {file: {words: [...]}} or list")
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ratio", type=float, default=1.25,
                    help="cap on how much the speech itself may be compressed")
    args = ap.parse_args()

    y, sr = sf.read(args.wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    total = len(y) / sr

    data = json.load(open(args.words, encoding="utf-8"))
    if isinstance(data, dict):
        entry = next(iter(data.values()))
        words = entry["words"] if isinstance(entry, dict) else entry
    else:
        words = data

    spans = speech_spans(words, total)
    speech = sum(b - a for a, b in spans)
    pauses = total - speech
    if speech <= 0.1:
        sf.write(args.out, y, sr)
        print("no speech spans, copied")
        return

    want_speech = args.target - pauses
    if want_speech < 0.3:
        want_speech = 0.3 * speech
    ratio = float(np.clip(speech / want_speech, 1.0 / args.max_ratio, args.max_ratio))

    out = []
    cursor = 0
    for a, b in spans:
        i0, i1 = int(a * sr), int(b * sr)
        if i0 > cursor:
            out.append(y[cursor:i0])          # pause kept as-is
        seg = y[i0:i1]
        if len(seg) > 32:
            seg = stretch_ffmpeg(seg, sr, ratio)
        out.append(seg)
        cursor = i1
    if cursor < len(y):
        out.append(y[cursor:])

    z = np.concatenate(out) if out else y
    sf.write(args.out, z, sr)
    new_dur = len(z) / sr
    print(f"speech ratio {ratio:.3f}  pauses {pauses:.2f}s kept  "
          f"{total:.2f}s -> {new_dur:.2f}s (target {args.target:.2f}s)")


if __name__ == "__main__":
    main()
