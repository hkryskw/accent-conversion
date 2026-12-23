#!/usr/bin/env python3
"""Diagnose the 'い' of 配(はい) in s01: how much was changed, over how long."""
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
prep = jp.prepare_learner_audio(WAV)
spans, score = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])

print("text:", TEXT)
print("morae:", len(groups))
for i, g in enumerate(groups):
    phones = "".join(p for _, _, p in g)
    t0, t1 = g[0][0], g[-1][1]
    if phones in ("hai", "ha", "i") or "h" in phones and "i" in phones:
        print(f"  mora {i:2d}: [{t0:.3f}, {t1:.3f}] {phones} "
              f"({t1-t0:.3f}s)")
# target: harvest median (same as _eval_s01_s10)
nd = E.native_distribution("VOICEACTRESS100_001")
med = nd["median"]

dump = "/tmp/s01_diag"
os.makedirs(dump, exist_ok=True)
out = "/tmp/s01_diag/s01_repaired.wav"
SR.repair(WAV, None, out, engine="world", mode="offset", text_parts=[TEXT],
          strength=0.6, max_shift_st=2.5, target_override=E.centre(med),
          dump_dir=dump)
import glob
npzs = sorted(glob.glob(os.path.join(dump, "*.npz")))
print("dump files:", [os.path.basename(p) for p in npzs])
d = np.load(os.path.join(dump, "03_f0_analysis.npz"), allow_pickle=True)
print("analysis keys:", d.files)
t = d["t_sec"]
for key in d.files:
    a = d[key]
    if hasattr(a, "shape") and a.shape == t.shape:
        print(" ", key, "shape", a.shape, "range",
              np.nanmin(a) if np.isfinite(a).any() else "-",
              np.nanmax(a) if np.isfinite(a).any() else "-")

# find the 'い' mora (phone 'i' preceded by 'h' in the same or previous mora)
# print by time for each h/i-containing mora
for i, g in enumerate(groups):
    t0, t1 = g[0][0], g[-1][1]
    phones = "".join(p for _, _, p in g)
    if phones == "i" or phones == "hai":
        m = (t >= t0 - 0.02) & (t <= t1 + 0.02)
        print(f"\nmora {i} [{t0:.3f},{t1:.3f}] {phones}")
        for j in np.where(m)[0][::2]:
            print(f"  t={t[j]:.3f} f0={d['f0_hz'][j]:7.1f} "
                  f"target={d['target_hz'][j]:7.1f} voiced={int(d['voiced'][j])} "
                  f"applied_st={d['offset_field_st'][j]:+.2f}")
