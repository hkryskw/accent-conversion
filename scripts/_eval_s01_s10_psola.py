#!/usr/bin/env python3
"""Run the same evaluation on the learner's s01-s10 (JVS sentences 001-010).

For each sentence:
  * repair toward the harvest-based 98-speaker median contour (template)
  * repair toward the BiGRU prediction
  * compare original / template-target / BiGRU-target against the native distribution
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

TEXTS = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                       encoding="utf-8"))
OUTDIR = os.path.join(AC, "samples/eval_s01_s10_psola")
os.makedirs(OUTDIR, exist_ok=True)

rows = []
for i in range(1, 11):
    name = f"s{i:02d}.wav"
    utt = f"VOICEACTRESS100_{i:03d}"
    wav = os.path.join(AC, "my_shadowing_16k", name)
    text = TEXTS.get(name)
    if not text:
        print("skip", name, "no text")
        continue
    prep = jp.prepare_learner_audio(wav)
    spans, score = SR.align(prep, text, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    nd = E.native_distribution(utt)
    med = nd["median"]
    if len(med) != len(groups):
        print("skip", name, "mora mismatch", len(med), len(groups))
        continue
    pred = predict_sentence_contour(text)
    pred = pred - np.nanmedian(pred)

    outs = {"original": wav}
    tgt_template = E.centre(med)
    out_t = os.path.join(OUTDIR, f"{name[:-4]}_to_template.wav")
    SR.repair(wav, None, out_t, engine="psola", mode="offset",
              text_parts=[text], strength=0.6, max_shift_st=2.5,
              target_override=tgt_template)
    outs["to_template"] = out_t
    out_b = os.path.join(OUTDIR, f"{name[:-4]}_to_bigru.wav")
    SR.repair(wav, None, out_b, engine="psola", mode="offset",
              text_parts=[text], strength=0.6, max_shift_st=2.5,
              target_override=pred)
    outs["to_bigru"] = out_b

    row = {"sentence": utt, "file": name, "morae": len(groups),
           "native_mean_r": round(nd["mean"], 3), "native_p10_r": round(nd["p10"], 3),
           "variants": {}}
    for tag, path in outs.items():
        st = E.robust_contour(path, groups)
        r = E.pearson(E.centre(st), E.centre(med))
        q = E.quality(path, original=wav)
        row["variants"][tag] = {
            "r_vs_median": round(r, 3),
            "percentile": round(float(np.mean(np.array(nd["r"]) < r) * 100), 1),
            "rmse": round(E.rmse(E.centre(st), E.centre(med)), 2),
            "span": round(E.span(st), 2),
            "crest_gt4": q["crest_gt4_frames"],
            "flatness": q.get("spectral_flatness"),
            "path": path,
        }
    rows.append(row)
    print(f"  {utt}: native mean {nd['mean']:.3f} | orig "
          f"{row['variants']['original']['r_vs_median']:+.3f} "
          f"({row['variants']['original']['percentile']:.1f}%) -> template "
          f"{row['variants']['to_template']['r_vs_median']:+.3f} "
          f"({row['variants']['to_template']['percentile']:.1f}%) | bigru "
          f"{row['variants']['to_bigru']['r_vs_median']:+.3f} "
          f"({row['variants']['to_bigru']['percentile']:.1f}%)", flush=True)

json.dump(rows, open(os.path.join(OUTDIR, "eval_s01_s10.json"), "w",
                     encoding="utf-8"), ensure_ascii=False, indent=2)

# summary table
print("\n=== SUMMARY (10 sentences) ===")
print(f"{'utterance':18} {'orig%':>7} {'template%':>10} {'bigru%':>7} | "
      f"{'orig_r':>7} {'templ_r':>8} {'bigru_r':>8}")
for row in rows:
    o = row["variants"]["original"]; t = row["variants"]["to_template"]
    b = row["variants"]["to_bigru"]
    print(f"{row['sentence']:18} {o['percentile']:7.1f} {t['percentile']:10.1f} "
          f"{b['percentile']:7.1f} | {o['r_vs_median']:7.3f} "
          f"{t['r_vs_median']:8.3f} {b['r_vs_median']:8.3f}")
for key in ("original", "to_template", "to_bigru"):
    vals = [r["variants"][key]["percentile"] for r in rows]
    rr = [r["variants"][key]["r_vs_median"] for r in rows]
    print(f"  {key:12} mean percentile {np.mean(vals):5.1f}  "
          f"median {np.median(vals):5.1f}   mean r {np.mean(rr):+.3f}")
print("  ->", os.path.join(OUTDIR, "eval_s01_s10.json"))
