#!/usr/bin/env python3
"""Tempo-normalise the content-safe (style OFF) outputs to the native speaking rate.

Pitch-preserving time stretch via librosa (phase vocoder). Target duration per
utterance = the native speaker's duration for the same sentence.
"""
import argparse
import json
import os

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", default=os.path.join(AC, "baseline_outputs", "real10_nostyle"))
    ap.add_argument("--native-dir", default="/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit")
    ap.add_argument("--mapping", default=os.path.join(AC, "my_shadowing_16k", "mapping.json"))
    ap.add_argument("--out-dir", default=os.path.join(AC, "baseline_outputs", "real10_nostyle_tempo2"))
    ap.add_argument("--rate", type=float, default=0.0,
                    help="fixed stretch rate; 0 = per-utterance from native duration")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.mapping, encoding="utf-8") as f:
        mapping = json.load(f)
    mapping.sort(key=lambda m: m["take"])

    def native_name(gt_utt_id):
        return gt_utt_id.rsplit("parallel100_", 1)[-1]

    rows = []
    for m in mapping:
        conv = os.path.join(args.conv_dir, f"conv_{m['decoded']}")
        native = os.path.join(args.native_dir, native_name(m["gt_utt_id"]) + ".wav")
        if not (os.path.exists(conv) and os.path.exists(native)):
            print(f"[skip] {m['decoded']}")
            continue
        y, sr = sf.read(conv, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        n_y, n_sr = sf.read(native, dtype="float32")
        if n_y.ndim > 1:
            n_y = n_y.mean(axis=1)
        dur, nat = len(y) / sr, len(n_y) / n_sr
        rate = args.rate if args.rate > 0 else dur / nat
        rate = float(np.clip(rate, 0.6, 1.8))
        y2 = librosa.effects.time_stretch(y, rate=rate)
        out = os.path.join(args.out_dir, f"conv_{m['decoded']}")
        sf.write(out, y2, sr)
        rows.append({"file": m["decoded"], "rate": round(rate, 3),
                     "dur_before": round(dur, 3), "dur_after": round(len(y2) / sr, 3),
                     "dur_native": round(nat, 3)})
        print(f"{m['decoded']:10} rate={rate:.3f}  {dur:5.2f}s -> {len(y2)/sr:5.2f}s (native {nat:5.2f}s)")

    with open(os.path.join(args.out_dir, "tempo_info.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("written ->", args.out_dir)


if __name__ == "__main__":
    main()
