#!/usr/bin/env python3
"""Repair a whole recording in ONE pass, splitting the TEXT (not the audio) into sentences.

Why split text only: a long take used to be cut at the pauses, each part repaired and the
pieces spliced back. Every splice is a decision about where a word goes, which is exactly the
timing/word-order risk. Here the audio is never cut -- it is aligned against the entire
transcript, the target contour is the concatenation of the per-sentence predictions, and WORLD
synthesises the file once. Output frame count == input frame count, so every word keeps its
position.

Usage:
    python repair_paragraph.py --wav IN.wav --text "句子一。句子二。" --out OUT.wav
    python repair_paragraph.py --wav IN.wav --text-file ref.txt --out OUT.wav
Each line of the text file is one sentence; otherwise sentences are split on 。！？.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from sentence_standard import is_short_word  # noqa: E402


def split_sentences(text):
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?])", text)]
    parts = [p for p in parts if p]
    return parts or [text]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text", default=None)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-st", type=float, default=6.0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--max-shift-st", type=float, default=8.0)
    ap.add_argument("--engine", choices=["world", "psola", "bigvgan"], default="psola")
    ap.add_argument("--tempo-native", action="store_true",
                    help="also move the speaking rate toward native (changes duration!)")
    a = ap.parse_args()

    if a.text_file:
        raw = open(a.text_file, encoding="utf-8").read()
        parts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    else:
        parts = split_sentences(a.text or "")
    if not parts:
        raise SystemExit("需要 --text 或 --text-file")
    for p in parts:
        if is_short_word(p):
            raise SystemExit(f"短孤立词疑似：{p}（请用 accent_report.py 做词级判定）")

    out = a.out or os.path.splitext(a.wav)[0] + "_fixed.wav"
    full = "".join(parts)
    print(f"句子数 {len(parts)}：")
    for i, p in enumerate(parts, 1):
        print(f"  {i}. {p}")

    info = SR.repair(a.wav, None, out, engine=a.engine, mode="offset", max_st=a.max_st,
                     text_parts=parts, tempo_native=a.tempo_native,
                     strength=a.strength, max_shift_st=a.max_shift_st)
    print("\n结果：")
    for k in ("r_before", "r_after", "r_after_method", "base_hz_before",
              "target_median_hz", "final_dur_s"):
        print(f"  {k}: {info.get(k)}")

    d_in = sf.info(a.wav).duration
    d_out = sf.info(out).duration
    print(f"  时长 {d_in:.3f}s -> {d_out:.3f}s  ({d_out-d_in:+.3f}s)")

    # loudness-matched before/after for listening
    TARGET = 10 ** (-1.0 / 20)
    base = os.path.splitext(out)[0]
    for tag, src in ((f"{base}_before_lm.wav", a.wav), (f"{base}_after_lm.wav", out)):
        y, sr = sf.read(src, dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        sf.write(tag, (y * (TARGET / np.abs(y).max())).astype("float32"), sr)
    print(f"  对比音频：{base}_before_lm.wav / {base}_after_lm.wav")
    json.dump({"parts": parts, "r_before": info.get("r_before"),
               "r_after": info.get("r_after"),
               "dur_in": d_in, "dur_out": d_out},
              open(os.path.splitext(out)[0] + "_result.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
