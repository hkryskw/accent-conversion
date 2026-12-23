#!/usr/bin/env python3
"""Diagnose long13: where does PSOLA fall short of the target, vs WORLD?"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

BASE = os.path.join(AC, "samples/long1")
WAV = os.path.join(BASE, "long13.wav")
parts = [ln.strip() for ln in open(os.path.join(BASE, "ref.txt"), encoding="utf-8")
         if ln.strip()]

prep = jp.prepare_learner_audio(WAV)
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
print("morae:", len(groups))

# target = per-sentence BiGRU, concatenated, mean-centred (same as repair text_parts path)
preds = [predict_sentence_contour(p) for p in parts]
sentence_lens = [len(p) for p in preds]
tmpl = np.concatenate(preds)
tmpl = tmpl - np.nanmedian(tmpl)
print("sentence mora counts:", sentence_lens, "total", len(tmpl))

files = {
    "original": WAV,
    "psola": os.path.join(BASE, "long13_psola_api.wav"),
    "world": os.path.join(BASE, "long13_world_buffered.wav"),
    "bigvgan": os.path.join(BASE, "long13_bigvgan.wav"),
}
st = {}
for name, p in files.items():
    if os.path.exists(p):
        st[name] = E.centre(E.robust_contour(p, groups))
print("\noverall r vs target / RMSE vs target / span:")
for name in ("original", "psola", "world", "bigvgan"):
    if name not in st:
        continue
    r = E.pearson(st[name], tmpl)
    rm = E.rmse(st[name], tmpl)
    print(f"  {name:9} r {r:+.3f}  rmse {rm:5.2f} st  span {E.span(st[name]):5.2f}")

# per-sentence r
print("\nper-sentence r vs target:")
off = 0
for i, L in enumerate(sentence_lens):
    sl = slice(off, off + L)
    row = []
    for name in ("original", "psola", "world"):
        if name in st:
            row.append(f"{name} {E.pearson(st[name][sl], tmpl[sl]):+.3f}")
    print(f"  sentence {i+1} ({L} morae): " + " | ".join(row))
    off += L

# where does PSOLA deviate most?
print("\ntop 12 morae where PSOLA misses the target most:")
res = np.abs(st["psola"] - tmpl) if "psola" in st else None
if res is not None:
    idx = np.argsort(-res)[:12]
    for i in idx:
        g = groups[i]
        t0 = g[0][0]
        phones = "".join(p for _, _, p in g)
        worldv = st["world"][i] if "world" in st else np.nan
        print(f"  mora {i:3d} t={t0:6.2f}s {phones:4} orig {st['original'][i]:+5.2f} "
              f"tgt {tmpl[i]:+5.2f} psola {st['psola'][i]:+5.2f} "
              f"world {worldv:+5.2f} | residual psola {res[i]:.2f} st")

# demand (what needed) vs residual, per engine
demand = np.abs(tmpl - st["original"])
for name in ("psola", "world"):
    if name in st:
        r_d = np.corrcoef(demand[np.isfinite(demand)],
                          np.abs(st[name] - tmpl)[np.isfinite(demand)])[0, 1]
        print(f"\ncorr(demand, residual) {name}: {r_d:+.3f}")
        print(f"  demand: mean {np.nanmean(demand):.2f} st, >1.5 st: "
              f"{int((demand > 1.5).sum())}/{int(np.isfinite(demand).sum())}")
        print(f"  residual {name}: mean {np.nanmean(np.abs(st[name]-tmpl)):.2f} st, "
              f">1.5 st: {int((np.abs(st[name]-tmpl) > 1.5).sum())}/"
              f"{int(np.isfinite(demand).sum())}")
