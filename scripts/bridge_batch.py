#!/usr/bin/env python3
"""Stage-1 inference bridge (v1): predicted native tempo applied to the learner's audio,
then Seed-VC renders it in the learner's own timbre.

    learner wav + text
      -> pyopenjtalk features (identical to training)
      -> Duration & F0 predictors (speaker-conditioned, target = chosen JVS voice)
      -> predicted total duration (calibrated)
      -> pitch-preserving time stretch of the learner's audio
      -> Seed-VC V2, convert_style=False, timbre reference = the learner's own recording

v1 only transfers *global tempo*. Per-phone timing and the F0 contour need per-phone
warping/pitch modification (v2) — documented in the report.
"""
import argparse
import json
import os
import sys

import joblib
import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
MODEL_DIR = os.path.join(DS, "prosody_model")
SEEDVC = "/mnt/d/自研模型/seed-vc"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prosody_features import phones_from_text  # noqa: E402


def load_predictors():
    with open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    dur = joblib.load(os.path.join(MODEL_DIR, "dur.joblib"))
    f0 = joblib.load(os.path.join(MODEL_DIR, "f0.joblib"))
    spk = __import__("pandas").read_parquet(os.path.join(DS, "speakers.parquet"))
    return vocab, meta, dur, f0, spk


def predict_durations(phones, vocab, meta, dur, spk_stats, target_spk):
    """Left-to-right duration prediction (prev_dur feeds the next phone)."""
    spk_row = spk_stats[spk_stats.spk_id == target_spk].iloc[0]
    prev_dur = float(spk_row.mean_phone_ms)
    cats, nums = meta["cats"], meta["nums"]
    rows, total = [], 0.0
    for i, p in enumerate(phones):
        prev_phone = phones[i - 1]["phone"] if i > 0 else "<s>"
        next_phone = phones[i + 1]["phone"] if i + 1 < len(phones) else "</s>"
        feats = {
            "phone": p["phone"], "prev_phone": prev_phone, "next_phone": next_phone,
            "spk_id": target_spk,
            "a_prev": p["a_prev"], "a_cur": p["a_cur"], "a_next": p["a_next"],
            "f_mora": p["f_mora"], "f_ap": p["f_ap"], "j_pos": p["j_pos"], "j_len": p["j_len"],
            "k_cur": p["k_cur"], "k_total": p["k_total"], "k_phones": p["k_phones"],
            "pos_rel": p["pos_rel"], "prev_dur": prev_dur,
            "is_pause": 1.0 if p["is_pause"] else 0.0,
        }
        x_cat = np.array([[vocab[c].get(feats[c], 0) for c in cats]], dtype="float32")
        x_num = np.array([[feats[n] for n in nums]], dtype="float32")
        log_dur = dur.predict(np.column_stack([x_cat, x_num]))[0]
        d = float(np.exp(log_dur))
        rows.append({"phone": p["phone"], "pred_ms": round(d, 1), "is_pause": p["is_pause"]})
        total += d
        prev_dur = d
    return rows, total


def stretch_to(y, sr, target_sec, clamp=(0.7, 1.6), stretcher="librosa", tmp_path=None):
    cur = len(y) / sr
    ratio = float(np.clip(cur / target_sec, clamp[0], clamp[1]))
    if abs(ratio - 1.0) < 0.01:
        return y, ratio, cur
    if stretcher == "ffmpeg":
        import subprocess
        import tempfile
        tmp_in = tmp_path + ".in.wav"
        tmp_out = tmp_path + ".out.wav"
        sf.write(tmp_in, y, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp_in,
                        "-filter:a", f"atempo={ratio:.6f}", tmp_out], check=True)
        y2, _ = sf.read(tmp_out, dtype="float32")
        os.remove(tmp_in)
        os.remove(tmp_out)
        return y2, ratio, cur
    if stretcher == "rubberband":
        import subprocess
        tmp_in = tmp_path + ".in.wav"
        tmp_out = tmp_path + ".out.wav"
        sf.write(tmp_in, y, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp_in,
                        "-filter:a", f"rubberband=tempo={ratio:.6f}:pitch=1.0:pitchq=quality",
                        tmp_out], check=True)
        y2, _ = sf.read(tmp_out, dtype="float32")
        os.remove(tmp_in)
        os.remove(tmp_out)
        return y2, ratio, cur
    return librosa.effects.time_stretch(y, rate=ratio), ratio, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=os.path.join(AC, "my_shadowing_16k"))
    ap.add_argument("--texts", default=os.path.join(AC, "my_shadowing_16k", "transcripts.json"))
    ap.add_argument("--target-spk", default="jvs001", help="JVS voice whose timing we borrow")
    ap.add_argument("--out", default=os.path.join(AC, "baseline_outputs", "bridge_v1"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--diffusion-steps", type=int, default=25)
    ap.add_argument("--similarity-cfg-rate", type=float, default=0.7)
    ap.add_argument("--cfm-ckpt", default=None, help="fine-tuned CFM checkpoint")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these transcript keys, e.g. s02.wav s04.wav")
    ap.add_argument("--content-dir", default=None,
                    help="use audio from here as the CONTENT source (file names must match "
                         "the transcript keys); the timbre reference still comes from "
                         "--wav-dir. Used to synthesise from a native reference rendition.")
    ap.add_argument("--intelligibility-cfg-rate", type=float, default=0.7)
    ap.add_argument("--stretch-stage", choices=["none", "pre", "post"], default="post",
                    help="none: VC only (no tempo control) — the reference point")
    ap.add_argument("--stretcher", choices=["librosa", "ffmpeg", "rubberband"], default="librosa",
                    help="librosa = phase vocoder; ffmpeg atempo = WSOLA; "
                         "rubberband = ffmpeg rubberband filter (formant-preserving)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stretched_dir = os.path.join(args.out, "_stretched")
    os.makedirs(stretched_dir, exist_ok=True)

    vocab, meta, dur, f0, spk_stats = load_predictors()
    cal = meta["calibration"]
    with open(args.texts, encoding="utf-8") as f:
        texts = json.load(f)
    if args.only:
        keep = set(args.only)
        texts = {k: v for k, v in texts.items() if k in keep}
        print(f"[only] {len(texts)} utterances selected: {sorted(texts)}")

    # ---- plan (predict + stretch), no GPU yet
    plans = []
    print(f"{'file':10}{'pred_s':>8}{'actual_s':>10}{'ratio':>7}  target_spk={args.target_spk}")
    for name in sorted(texts):
        wav = os.path.join(args.wav_dir, name)
        if not os.path.exists(wav):
            print(f"[skip] {name}: missing wav")
            continue
        phones = phones_from_text(texts[name])
        per_phone, total_pred = predict_durations(phones, vocab, meta, dur, spk_stats,
                                                  args.target_spk)
        total_pred_cal = cal["slope"] * total_pred + cal["intercept_ms"]
        y, sr = sf.read(wav, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        target_sec = max(total_pred_cal, 500.0) / 1000.0
        if args.content_dir:
            src_for_vc = os.path.join(args.content_dir, name)
            ratio, cur = 1.0, len(y) / sr
        elif args.stretch_stage == "pre":
            y2, ratio, cur = stretch_to(
                y, sr, target_sec, stretcher=args.stretcher,
                tmp_path=os.path.join(stretched_dir, name))
            out_stretch = os.path.join(stretched_dir, f"stretched_{name}")
            sf.write(out_stretch, y2, sr)
            src_for_vc = out_stretch
        else:
            src_for_vc = wav
            ratio, cur = 1.0, len(y) / sr
        plans.append({"name": name, "wav": wav, "source_for_vc": src_for_vc,
                      "pred_ms_raw": round(total_pred, 1),
                      "pred_ms_cal": round(total_pred_cal, 1),
                      "actual_s": round(cur, 3), "target_s": round(target_sec, 3),
                      "ratio": round(ratio, 3), "phones": per_phone})
        print(f"{name:10}{target_sec:>8.2f}{cur:>10.2f}{ratio:>7.3f}")

    with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plans, f, ensure_ascii=False, indent=2)

    # ---- render with Seed-VC (one model load)
    sys.path.insert(0, SEEDVC)
    os.chdir(SEEDVC)
    import inference_v2 as iv2
    import argparse as ap2
    import torch

    ns = ap2.Namespace(
        diffusion_steps=args.diffusion_steps, length_adjust=1.0,
        intelligibility_cfg_rate=args.intelligibility_cfg_rate,
        similarity_cfg_rate=args.similarity_cfg_rate,
        top_p=0.9, temperature=1.0, repetition_penalty=1.0,
        convert_style=False, anonymization_only=False, compile=False,
        cfm_checkpoint_path=args.cfm_ckpt, ar_checkpoint_path=None,
    )

    print("\n=== rendering (Seed-VC style=OFF, timbre ref = learner's own recording) ===")
    import zlib
    for plan in plans:
        # seed from the FILE NAME, not the list position: a single-file run must
        # reproduce the same audio as the batch run (checkpoint comparison)
        seed_i = args.seed + (zlib.crc32(plan["name"].encode()) % 10000)
        torch.manual_seed(seed_i)
        audio = iv2.convert_voice_v2(plan["source_for_vc"], plan["wav"], ns)
        if audio is None:
            print(f"[fail] {plan['name']}")
            continue
        sr, wav = audio
        if args.stretch_stage == "post":
            y = wav.astype("float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            y, ratio, cur = stretch_to(y, sr, plan["target_s"],
                                       stretcher=args.stretcher,
                                       tmp_path=os.path.join(args.out, plan["name"]))
            wav = y
            plan["post_ratio"] = round(ratio, 3)
            plan["conv_before_s"] = round(cur, 3)
        out = os.path.join(args.out, f"conv_{plan['name']}")
        sf.write(out, wav, sr)
        print(f"[ok] {plan['name']} -> {out}")

    with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plans, f, ensure_ascii=False, indent=2)
    print("\nout ->", args.out)


if __name__ == "__main__":
    main()
