#!/usr/bin/env python3
"""Same-sentence comparison: converted output vs a native speaker's production of the
SAME sentence (JVS parallel100). Content matches, so F0/duration differences are
meaningful in a way cross-sentence correlation is not.

Reports per utterance:
  f0_corr_vs_native   time-normalised Pearson r of voiced F0 contours
  dur_ratio_vs_native converted_duration / native_duration
  p10/p90 shifts      pitch range comparison (Hz)
  f0_corr_src_native  the source recording's own correlation (the "before" baseline)
"""
import argparse
import glob
import json
import os

import numpy as np
import parselmouth
import soundfile as sf


def f0_contour(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch(pitch_floor=60, pitch_ceiling=500, time_step=0.01)
    return pitch.selected_array["frequency"].astype(float), len(y) / sr


def stats(f0):
    v = f0[f0 > 0]
    if v.size < 5:
        return {"mean": None, "p10": None, "p90": None}
    return {"mean": float(np.mean(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90))}


def corr(a, b, n=100):
    va, vb = a[a > 0], b[b > 0]
    if va.size < 10 or vb.size < 10:
        return None
    ga = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, va.size), va)
    gb = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, vb.size), vb)
    if ga.std() < 1e-6 or gb.std() < 1e-6:
        return None
    return float(np.corrcoef(ga, gb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--native-dir", required=True,
                    help="dir with the native speaker's same-sentence wavs")
    ap.add_argument("--mapping", required=True, help="mapping.json from prepare_shadowing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.mapping, encoding="utf-8") as f:
        mapping = json.load(f)
    mapping.sort(key=lambda m: m["take"])

    def native_name(gt_utt_id):
        # "jvs001_parallel100_VOICEACTRESS100_001" -> "VOICEACTRESS100_001"
        for marker in ("parallel100_", "nonpara30_"):
            if marker in gt_utt_id:
                return gt_utt_id.rsplit(marker, 1)[-1]
        return gt_utt_id

    rows = []
    for m in mapping:
        src = os.path.join(args.src_dir, m["decoded"])
        conv = os.path.join(args.conv_dir, f"conv_{m['decoded']}")
        native = os.path.join(args.native_dir, native_name(m["gt_utt_id"]) + ".wav")
        if not (os.path.exists(conv) and os.path.exists(native)):
            print(f"[skip] missing conv/native for {m['decoded']}")
            continue
        sf0, sdur = f0_contour(src)
        cf0, cdur = f0_contour(conv)
        nf0, ndur = f0_contour(native)
        rows.append({
            "take": m["take"],
            "file": m["decoded"],
            "gt_utt_id": m["gt_utt_id"],
            "dur_src": round(sdur, 3),
            "dur_conv": round(cdur, 3),
            "dur_native": round(ndur, 3),
            "dur_ratio_vs_native": round(cdur / ndur, 3),
            "dur_ratio_src_vs_native": round(sdur / ndur, 3),
            "f0_corr_vs_native": corr(cf0, nf0),
            "f0_corr_src_vs_native": corr(sf0, nf0),
            "f0_conv": stats(cf0),
            "f0_native": stats(nf0),
            "f0_src": stats(sf0),
        })

    def mean_of(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    print(f"{'take':5}{'file':10}{'dur_conv/nat':>13}{'dur_src/nat':>12}"
          f"{'F0corr_conv_nat':>17}{'F0corr_src_nat':>16}")
    for r in rows:
        print(f"{r['take']:<5}{r['file']:10}{r['dur_ratio_vs_native']:>13}"
              f"{r['dur_ratio_src_vs_native']:>12}"
              f"{(r['f0_corr_vs_native'] if r['f0_corr_vs_native'] is not None else float('nan')):>17.3f}"
              f"{(r['f0_corr_src_vs_native'] if r['f0_corr_src_vs_native'] is not None else float('nan')):>16.3f}")

    summary = {
        "conv_dir": args.conv_dir,
        "native_dir": args.native_dir,
        "n": len(rows),
        "mean_f0_corr_vs_native": mean_of("f0_corr_vs_native"),
        "mean_f0_corr_src_vs_native": mean_of("f0_corr_src_vs_native"),
        "mean_dur_ratio_vs_native": mean_of("dur_ratio_vs_native"),
        "mean_dur_ratio_src_vs_native": mean_of("dur_ratio_src_vs_native"),
        "rows": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nmean F0 corr vs native : converted {summary['mean_f0_corr_vs_native']} "
          f"vs source {summary['mean_f0_corr_src_vs_native']}")
    print(f"mean duration ratio    : converted {summary['mean_dur_ratio_vs_native']} "
          f"vs source {summary['mean_dur_ratio_src_vs_native']}")
    print("written ->", args.out)


if __name__ == "__main__":
    main()
