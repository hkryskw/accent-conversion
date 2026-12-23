#!/usr/bin/env python3
"""Generate listening variants of s01 to separate 'pitch change' from 'WORLD resynthesis'."""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402

TEXT = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                     encoding="utf-8"))["s01.wav"]
WAV = os.path.join(AC, "my_shadowing_16k/s01.wav")
OUT = os.path.join(AC, "samples/s01_variants")
os.makedirs(OUT, exist_ok=True)
prep = jp.prepare_learner_audio(WAV)
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
nd = E.native_distribution("VOICEACTRESS100_001")
tmpl = E.centre(nd["median"])
self_st = E.centre(jp.mora_f0_st(prep, groups))

variants = [
    ("world_current", "world", dict()),
    ("world_self", "world", dict(target=self_st)),
    ("psola_current", "psola", dict()),
    ("psola_self", "psola", dict(target=self_st)),
    ("world_strength04", "world", dict(strength=0.4)),
    ("world_log", "world", dict(curve="log", tau_st=1.0)),
    ("world_deadzone15", "world", dict(deadzone_st=1.5)),
    ("world_buffer30ms", "world", dict(buffer=0.03)),
]
rows = []
for name, engine, kw in variants:
    tgt = kw.pop("target", tmpl)
    buf = kw.pop("buffer", None)
    out = os.path.join(OUT, f"{name}.wav")
    if buf is not None:
        old = SR._BUFFER_S
        SR._BUFFER_S = buf
    try:
        SR.repair(WAV, None, out, engine=engine, mode="offset",
                  text_parts=[TEXT], strength=kw.get("strength", 0.6),
                  max_shift_st=kw.get("max_shift_st", 2.5),
                  curve=kw.get("curve", "linear"),
                  tau_st=kw.get("tau_st", 1.0),
                  deadzone_st=kw.get("deadzone_st", 0.0),
                  target_override=tgt)
    finally:
        if buf is not None:
            SR._BUFFER_S = old
    st = E.robust_contour(out, groups)
    r = E.pearson(E.centre(st), tmpl)
    q = E.quality(out, original=WAV)
    rows.append({"name": name, "r_vs_template": round(r, 3),
                 "percentile": round(float(np.mean(np.asarray(nd["r"]) < r) * 100), 1),
                 "crest_gt4": q["crest_gt4_frames"], "flatness": q.get("spectral_flatness"),
                 "path": out})
    print(f"{name:18} r {r:+.3f}  pct {rows[-1]['percentile']:5.1f}  "
          f"crest>4 {q['crest_gt4_frames']:3d}  flat {q.get('spectral_flatness')}")
json.dump(rows, open(os.path.join(OUT, "variants.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
