#!/usr/bin/env python3
"""Does iterating PSOLA repair (output -> new original) help?

Cases: long13 (BiGRU target), rec16 (BiGRU target), s01 (native-median template target).
Settings: low (0.6/2.5) and full (1.0/8.0), 3 passes each.
Measures per pass: harvest r/RMSE vs target, crest>4, flatness, peak.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

TEXTS = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                       encoding="utf-8"))


def groups_of(wav, text):
    prep = jp.prepare_learner_audio(wav)
    spans, _ = SR.align(prep, text, SR.CKPT)
    return jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                           if s["start"] is not None])


def run_case(name, wav, parts, target, outdir, settings):
    text = "".join(parts)
    rows = []
    for mode, strength, cap in settings:
        cur = wav
        for it in range(1, 4):
            out = os.path.join(outdir, f"{name}_{mode}_iter{it}.wav")
            kw = dict(engine="psola", mode="offset", text_parts=parts,
                      strength=strength, max_shift_st=cap)
            if target is not None:
                kw["target_override"] = target
            info = SR.repair(cur, None, out, **kw)
            g = groups_of(out, text)
            st = E.centre(E.robust_contour(out, g))
            r = E.pearson(st, target if target is not None else
                          E.centre(np.concatenate(
                              [predict_sentence_contour(p) for p in parts])))
            q = E.quality(out)
            rows.append((mode, it, r, info["r_after"], q["crest_gt4_frames"],
                         q.get("spectral_flatness"), q["peak"]))
            print(f"  {name:6} {mode:4} pass {it}: harvest r {r:+.3f}  "
                  f"internal {info['r_after']:+.3f}  crest>4 {q['crest_gt4_frames']:3d}  "
                  f"flat {q.get('spectral_flatness')}  peak {q['peak']:.3f}", flush=True)
            cur = out
    return rows


outroot = os.path.join(AC, "samples/iter_test")
os.makedirs(outroot, exist_ok=True)
rows = []
settings = [("low", 0.6, 2.5), ("full", 1.0, 8.0)]

# long13
parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
rows += run_case("long13", os.path.join(AC, "samples/long1/long13.wav"),
                 parts, None, outroot, settings)

# rec16 (BiGRU, no style)
parts = ["見て見て、あのさ、この飼い主は"]
rows += run_case("rec16", os.path.join(AC, "samples/rec16/rec16.wav"),
                 parts, None, outroot, settings)

# s01 (native median target)
parts = [TEXTS["s01.wav"]]
nd = E.native_distribution("VOICEACTRESS100_001")
rows += run_case("s01", os.path.join(AC, "my_shadowing_16k/s01.wav"),
                 parts, E.centre(nd["median"]), outroot, settings)
print("DONE")
