#!/usr/bin/env python3
"""Repair a take toward the style of its CLOSEST narrator in the 97-speaker library.

No threshold is used: the nearest speaker is simply taken. That speaker's prosody vector
gives the style targets, and the most directly usable one for the contour is the pitch
amplitude. The BiGRU prediction is a speaker-average contour and its dynamic range is
compressed (p90-p10 = 6.21 st here, vs ~9.8 st for the 100-sentence native medians and
~13 st for an individual narrator), so it is rescaled to the matched narrator's own
mora-level p90-p10 before being imposed.

Why not use speech rate / pauses too: the user requires the long take's duration to stay
identical (no reordering, no time warping), so tempo and pause edits are not applied.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402


def load_esp():
    spec = importlib.util.spec_from_file_location(
        "extract_speaker_profile",
        os.path.join(AC, "scripts", "extract_speaker_profile.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ESP = load_esp()


def mora_span_for_speaker(spk, n_utts=20):
    """Mean in-sentence mora-level pitch span (p90-p10) for one JVS speaker."""
    base = os.path.join(jp.JVS, spk, "parallel100")
    spans = []
    for u in sorted(jp.transcripts("parallel100"))[:n_utts]:
        lab = os.path.join(base, "lab", "mon", f"{u}.lab")
        wav = os.path.join(base, "wav24kHz16bit", f"{u}.wav")
        if not (os.path.exists(lab) and os.path.exists(wav)):
            continue
        y, sr = ESP._load_wav(wav)
        groups = jp.group_morae(jp.read_mon(lab))
        f0, t = ESP._f0_track(y, sr)
        ms = ESP._mora_st_from_frames(f0, t, groups)
        ms = ms[np.isfinite(ms)]
        if ms.size >= 5:
            spans.append(float(np.percentile(ms, 90) - np.percentile(ms, 10)))
    return float(np.mean(spans)) if spans else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--db", default=os.path.join(AC, "dataset", "jvs100_style_vectors.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--max-shift-st", type=float, default=2.5)
    ap.add_argument("--engine", choices=["world", "psola", "bigvgan"], default="world")
    ap.add_argument("--curve", choices=["linear", "log"], default="linear")
    ap.add_argument("--tau-st", type=float, default=1.0)
    ap.add_argument("--deadzone-st", type=float, default=0.0)
    ap.add_argument("--no-style-scale", action="store_true",
                    help="use the raw BiGRU contour (for comparison)")
    a = ap.parse_args()

    parts = [ln.strip() for ln in open(a.text_file, encoding="utf-8")
             if ln.strip()]
    full = "".join(parts)

    # ---------- 1) match ----------
    from align_phones import align
    prep = jp.prepare_learner_audio(a.wav)
    spans_dict, score = align(prep, full, SR.CKPT)
    spans = [(s["start"], s["end"], s["phone"]) for s in spans_dict
             if s["start"] is not None]
    y, sr = ESP._load_wav(prep)
    tp, pv, vec, n_mora = ESP.analyse(y, sr, spans)

    db = np.load(a.db, allow_pickle=True)
    ids = list(db["speaker_ids"])
    X = db["prosody_vectors"]
    z = ESP._standardise(vec, db["scaler_mean"], db["scaler_std"])
    sims = X @ z
    order = np.argsort(-sims)
    top1 = ids[int(order[0])]
    print(f"  CTC score {score:.2f}  morae {n_mora}")
    print(f"  学习者 f0 中位 {tp['f0_med_hz']:.1f} Hz   合法音域 "
          f"{tp['legal_lo_hz']:.1f}-{tp['legal_hi_hz']:.1f} Hz")
    print("\n  Top-5 匹配:")
    for r in range(5):
        i = int(order[r])
        print(f"    {r+1}. {ids[i]}  cos {sims[i]:+.3f}")

    # ---------- 2) matched speaker's pitch amplitude ----------
    sp_span = mora_span_for_speaker(top1)
    from seq_contour_predictor import predict_sentence_contour
    pred = np.concatenate([predict_sentence_contour(t) for t in parts])
    pred = pred - np.nanmedian(pred)
    tgt_span = float(np.nanpercentile(pred, 90) - np.nanpercentile(pred, 10))
    scale = sp_span / tgt_span if (np.isfinite(sp_span) and tgt_span > 1e-6) else 1.0
    print(f"\n  {top1} 逐拍客观音域跨度 {sp_span:.2f} st   BiGRU 目标轮廓 {tgt_span:.2f} st")
    if a.no_style_scale:
        scale = 1.0
        print("  (--no-style-scale: 使用原始 BiGRU 目标)")
    else:
        print(f"  -> 目标轮廓按 x{scale:.2f} 缩放至匹配者的音域幅度")

    target = pred * scale
    out = a.out or os.path.splitext(a.wav)[0] + "_style_matched.wav"
    info = SR.repair(a.wav, None, out, engine=a.engine, mode="offset",
                     text_parts=parts, strength=a.strength,
                     max_shift_st=a.max_shift_st, target_override=target,
                     curve=a.curve, tau_st=a.tau_st, deadzone_st=a.deadzone_st)
    print("\n  repair 结果:")
    for k in ("r_before", "r_after", "r_after_method", "base_hz_before",
              "target_median_hz", "final_dur_s"):
        print(f"    {k}: {info.get(k)}")

    # ---------- 3) output style check ----------
    from extract_speaker_profile import prosody_vector
    prep_out = jp.prepare_learner_audio(out)
    yd, sd = ESP._load_wav(prep_out)
    from align_phones import align as _align
    sdict2, _ = _align(prep_out, full, SR.CKPT)
    spans2 = [(s["start"], s["end"], s["phone"]) for s in sdict2 if s["start"] is not None]
    pv2, _ = prosody_vector(yd, sd, spans2, jp.group_morae(spans2))
    print(f"\n  输出音域跨度(逐帧) {pv2['pitch_span_p90_p10_st']:.2f} st "
          f"(学习者原 {pv['pitch_span_p90_p10_st']:.2f}, {top1} {db['prosody_features'][ids.index(top1)][1]:.2f})")

    json.dump({"match": {"top5": [{"speaker": ids[int(order[r])],
                                    "cosine": round(float(sims[order[r]]), 4)}
                                   for r in range(5)],
                         "matched": top1, "matched_span_st": sp_span},
               "target_span_st": tgt_span, "scale": scale,
               "learner": tp, "prosody_vector": [round(float(x), 4) for x in z],
               "prosody_raw": pv, "repair": {k: info.get(k) for k in
                                             ("r_before", "r_after", "r_after_method",
                                              "final_dur_s", "base_hz_before",
                                              "target_median_hz")},
               "out": os.path.abspath(out),
               "out_pitch_span": pv2["pitch_span_p90_p10_st"]},
              open(os.path.splitext(out)[0] + "_style.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
