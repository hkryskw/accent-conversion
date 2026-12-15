#!/usr/bin/env python3
"""Rank male JVS speakers as accent-conversion reference targets.

For each candidate: sample N parallel100 utterances, measure median F0, F0 spread,
mean duration and RMS level with praat-parselmouth, then report a ranked shortlist.
"""
import argparse
import json
import os
import statistics

import numpy as np
import parselmouth
import soundfile as sf

MANIFEST = "/mnt/d/自研模型/accent-conversion/clean_jvs/manifest.jsonl"


def f0_stats(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch(pitch_floor=60, pitch_ceiling=500, time_step=0.01)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    if len(voiced) < 10:
        return None
    return {
        "median": float(np.median(voiced)),
        "p10": float(np.percentile(voiced, 10)),
        "p90": float(np.percentile(voiced, 90)),
        "voiced_ratio": float(len(voiced) / max(len(f0), 1)),
        "dur": float(len(y) / sr),
        "rms_db": float(20 * np.log10(max(np.sqrt(np.mean(y ** 2)), 1e-9))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gender", default="M")
    ap.add_argument("--per-speaker", type=int, default=6)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--manifest", default=MANIFEST)
    args = ap.parse_args()

    by_spk = {}
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["gender"] != args.gender:
                continue
            by_spk.setdefault(r["spk_id"], []).append(r)

    rows = []
    for spk, recs in sorted(by_spk.items()):
        # only speakers with the full 130 utterances
        if len(recs) != 130:
            continue
        para = [r for r in recs if r["subset"] == "parallel100"]
        step = max(1, len(para) // args.per_speaker)
        sample = para[::step][: args.per_speaker]
        stats = [s for s in (f0_stats(r["wav_path"]) for r in sample) if s]
        if not stats:
            continue
        med = statistics.median(s["median"] for s in stats)
        rows.append({
            "spk": spk,
            "utts": len(recs),
            "median_f0": round(med, 1),
            "p10": round(statistics.median(s["p10"] for s in stats), 1),
            "p90": round(statistics.median(s["p90"] for s in stats), 1),
            "dur_med": round(statistics.median(s["dur"] for s in stats), 2),
            "rms_db": round(statistics.median(s["rms_db"] for s in stats), 1),
            "voiced_ratio": round(statistics.median(s["voiced_ratio"] for s in stats), 2),
        })

    # prefer typical male range (~90-150 Hz median), tight spread, healthy level, short utts
    def score(r):
        return (abs(r["median_f0"] - 120) / 100
                + (r["p90"] - r["p10"]) / 200
                + abs(r["rms_db"] + 26) / 12
                + (r["dur_med"] - 4.0) / 10)

    rows.sort(key=score)
    print(f"candidates={len(rows)} gender={args.gender}")
    hdr = f"{'spk':8}{'utts':>5}{'medF0':>8}{'p10':>7}{'p90':>7}{'dur_s':>7}{'rmsdB':>7}{'vratio':>7}"
    print(hdr)
    for r in rows[: args.top]:
        print(f"{r['spk']:8}{r['utts']:>5}{r['median_f0']:>8}{r['p10']:>7}{r['p90']:>7}"
              f"{r['dur_med']:>7}{r['rms_db']:>7}{r['voiced_ratio']:>7}")
    print("\nBEST:", rows[0]["spk"] if rows else "none")


if __name__ == "__main__":
    main()
