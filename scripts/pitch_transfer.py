#!/usr/bin/env python3
"""Stage-1 bridge v2: per-phone F0 transfer onto the already-rendered audio.

Takes a directory produced by bridge_batch.py (WSOLA pre-stretch + Seed-VC style=OFF),
predicts per-phone F0 for the target JVS speaker, and replaces the F0 contour with
WORLD (pyworld) resynthesis — spectral envelope (formants) untouched, so timbre stays.

Two pitch baselines:
  learner : keep the learner's absolute pitch, apply only the predicted *contour shape*
  target  : move to the target actor's pitch level as well

Only frames that were voiced in the original are re-voiced: silence and unvoiced
consonants keep their natural zero F0.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
MODEL_DIR = os.path.join(DS, "prosody_model")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prosody_features import phones_from_text  # noqa: E402

VOICED = set("a i u e o m n N my r y j b d g z v w".split())


def load_predictors():
    vocab = json.load(open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(MODEL_DIR, "dur.joblib"))
    f0m = joblib.load(os.path.join(MODEL_DIR, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))
    return vocab, meta, dur, f0m, spk


def predict(phones, vocab, meta, dur, f0m, spk_stats, target_spk):
    """Left-to-right duration + parallel F0 prediction (f0 uses predicted prev_dur)."""
    srow = spk_stats[spk_stats.spk_id == target_spk].iloc[0]
    prev_dur = float(srow.mean_phone_ms)
    out, total = [], 0.0
    for i, p in enumerate(phones):
        feats = {
            "phone": p["phone"],
            "prev_phone": phones[i - 1]["phone"] if i > 0 else "<s>",
            "next_phone": phones[i + 1]["phone"] if i + 1 < len(phones) else "</s>",
            "spk_id": target_spk,
            "a_prev": p["a_prev"], "a_cur": p["a_cur"], "a_next": p["a_next"],
            "f_mora": p["f_mora"], "f_ap": p["f_ap"],
            "j_pos": p["j_pos"], "j_len": p["j_len"],
            "k_cur": p["k_cur"], "k_total": p["k_total"], "k_phones": p["k_phones"],
            "pos_rel": p["pos_rel"], "prev_dur": prev_dur,
            "is_pause": 1.0 if p["is_pause"] else 0.0,
        }
        xc = np.array([[vocab[c].get(feats[c], 0) for c in meta["cats"]]], dtype="float32")
        xn = np.array([[feats[n] for n in meta["nums"]]], dtype="float32")
        d = float(np.exp(dur.predict(np.column_stack([xc, xn]))[0]))
        fn = np.array([[feats[n] for n in meta["nums_f0"]]], dtype="float32")
        st = float(f0m.predict(np.column_stack([xc, fn]))[0])
        out.append({"phone": p["phone"], "dur_ms": d, "f0_st": st,
                    "is_pause": p["is_pause"]})
        total += d
        prev_dur = d
    return out, total


def target_contour(preds, total_ms, n_frames, frame_period_s, f0_base, observed_f0):
    """Build a frame-level target F0 (Hz), 0 where the output was unvoiced."""
    bounds = np.cumsum([p["dur_ms"] for p in preds]) / max(total_ms, 1e-6)
    t_frames = np.arange(n_frames) * frame_period_s
    dur_s = n_frames * frame_period_s
    idx = np.clip(np.searchsorted(bounds, t_frames / max(dur_s, 1e-9), side="right"),
                  0, len(preds) - 1)
    tgt = np.zeros(n_frames, dtype=np.float64)
    for k, p in enumerate(preds):
        if p["phone"] not in VOICED or p["is_pause"]:
            continue
        hz = f0_base * (2.0 ** (p["f0_st"] / 12.0))
        hz = float(np.clip(hz, f0_base * 0.5, f0_base * 2.0))
        m = idx == k
        tgt[m] = hz
    # light smoothing over voiced frames only (25 ms)
    kernel = np.ones(5) / 5.0
    voiced = tgt > 0
    sm = np.convolve(tgt * voiced, kernel, mode="same")
    w = np.convolve(voiced.astype(float), kernel, mode="same")
    tgt = np.where(w > 0.5, sm / np.maximum(w, 1e-6), 0.0)
    # never impose F0 where the output had none
    tgt[observed_f0 <= 0] = 0.0
    return tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", default=os.path.join(AC, "baseline_outputs", "bridge_v3"))
    ap.add_argument("--wav-dir", default=os.path.join(AC, "my_shadowing_16k"))
    ap.add_argument("--texts", default=os.path.join(AC, "my_shadowing_16k", "transcripts.json"))
    ap.add_argument("--target-spk", default="jvs001")
    ap.add_argument("--f0-base", choices=["learner", "target"], default="learner")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frame-period", type=float, default=5.0)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(AC, "baseline_outputs", f"bridge_v4_{args.f0_base}")
    os.makedirs(out_dir, exist_ok=True)

    vocab, meta, dur, f0m, spk_stats = load_predictors()
    target_med = float(spk_stats[spk_stats.spk_id == args.target_spk].median_f0.iloc[0])
    texts = json.load(open(args.texts, encoding="utf-8"))
    fps = args.frame_period / 1000.0

    rows = []
    for name in sorted(texts):
        conv = os.path.join(args.conv_dir, f"conv_{name}")
        if not os.path.exists(conv):
            print(f"[skip] {name}")
            continue
        src = os.path.join(args.wav_dir, name)
        y, sr = sf.read(conv, dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)

        # pitch baseline: the learner's own median F0 for this utterance
        if args.f0_base == "learner":
            import parselmouth
            p = parselmouth.Sound(src).to_pitch(pitch_floor=60, pitch_ceiling=400,
                                                time_step=0.01)
            v = p.selected_array["frequency"]
            v = v[v > 0]
            base = float(np.median(v)) if v.size else 120.0
        else:
            base = target_med

        phones = phones_from_text(texts[name])
        preds, total_ms = predict(phones, vocab, meta, dur, f0m, spk_stats, args.target_spk)

        f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=args.frame_period)
        sp = pw.cheaptrick(y, f0, t, sr)
        ap_ = pw.d4c(y, f0, t, sr)
        tgt = target_contour(preds, total_ms, len(f0), fps, base, f0)
        y2 = pw.synthesize(tgt, sp, ap_, sr, frame_period=args.frame_period)

        out = os.path.join(out_dir, f"conv_{name}")
        sf.write(out, y2.astype("float32"), sr)

        obs = np.median(f0[f0 > 0]) if (f0 > 0).any() else 0.0
        new = np.median(tgt[tgt > 0]) if (tgt > 0).any() else 0.0
        rows.append({"file": name, "base_hz": round(base, 1),
                     "observed_median": round(float(obs), 1),
                     "target_median": round(float(new), 1),
                     "voiced_frac": round(float((tgt > 0).mean()), 3)})
        print(f"{name:10} base={base:6.1f} obs={obs:6.1f} -> tgt={new:6.1f} "
              f"voiced={rows[-1]['voiced_frac']:.2f}")

    json.dump(rows, open(os.path.join(out_dir, "pitch_plan.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nout ->", out_dir)


if __name__ == "__main__":
    main()
