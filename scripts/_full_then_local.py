#!/usr/bin/env python3
"""Pass 1 = full correction; pass 2 = local surgery limited by deadzone.

Cases: long13, rec16 (BiGRU target), s01 (native median target).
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
OUT = os.path.join(AC, "samples/iter_test")


def groups_of(wav, text):
    prep = jp.prepare_learner_audio(wav)
    spans, _ = SR.align(prep, text, SR.CKPT)
    return jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                           if s["start"] is not None])


cases = {
    "long13": ([ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                          encoding="utf-8") if ln.strip()], None),
    "rec16": (["見て見て、あのさ、この飼い主は"], None),
    "s01": ([TEXTS["s01.wav"]],
            E.centre(E.native_distribution("VOICEACTRESS100_001")["median"])),
}

variants = [
    ("dz0.5_full", dict(strength=1.0, max_shift_st=8.0, deadzone_st=0.5)),
    ("dz1.0_full", dict(strength=1.0, max_shift_st=8.0, deadzone_st=1.0)),
    ("dz1.5_full", dict(strength=1.0, max_shift_st=8.0, deadzone_st=1.5)),
    ("dz0.5_low", dict(strength=0.6, max_shift_st=2.5, deadzone_st=0.5)),
    ("dz1.0_low", dict(strength=0.6, max_shift_st=2.5, deadzone_st=1.0)),
]

for name, (parts, target) in cases.items():
    text = "".join(parts)
    if target is None:
        target = E.centre(np.concatenate([predict_sentence_contour(p) for p in parts]))
    pass1 = os.path.join(OUT, f"{name}_full_iter1.wav")
    g = groups_of(pass1, text)
    st1 = E.centre(E.robust_contour(pass1, g))
    res = np.abs(st1 - target)
    fin = np.isfinite(res)
    print(f"\n=== {name} ===")
    print(f"  after pass1 full: r {E.pearson(st1, target):+.3f} | residual "
          f"mean {np.nanmean(res):.2f} p90 {np.nanpercentile(res,90):.2f} "
          f"max {np.nanmax(res):.2f} | >0.5:{int((res>0.5).sum())} "
          f">1.0:{int((res>1.0).sum())} >1.5:{int((res>1.5).sum())}/{int(fin.sum())}")
    for vname, kw in variants:
        out = os.path.join(OUT, f"{name}_full_then_{vname}.wav")
        rkw = dict(engine="psola", mode="offset", text_parts=parts, **kw)
        if name == "s01":
            rkw["target_override"] = target
        SR.repair(pass1, None, out, **rkw)
        g2 = groups_of(out, text)
        st2 = E.centre(E.robust_contour(out, g2))
        r2 = E.pearson(st2, target)
        q = E.quality(out)
        print(f"  {vname:12} r {r2:+.3f}  rmse {E.rmse(st2, target):5.2f}  "
              f"crest>4 {q['crest_gt4_frames']:3d}  flat {q.get('spectral_flatness')}",
              flush=True)
print("DONE")
