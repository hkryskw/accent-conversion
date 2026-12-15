#!/usr/bin/env python3
"""Dump every intermediate stage of the pitch repair for one take, and plot the curves.

Runs the REAL repair() with dump_dir set, so the artefacts are exactly the arrays the
production path used -- not a re-implementation that could drift.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sentence_repair as SR  # noqa: E402

TAKE = "samples/VOICEACTRESS100_003_standard_take1.wav"
UTT = "VOICEACTRESS100_003"
OUT = os.path.join(AC, "samples", "pipeline_stages", "003_take1")

os.makedirs(OUT, exist_ok=True)
shutil_src = os.path.abspath(TAKE)
import shutil  # noqa: E402
shutil.copyfile(shutil_src, os.path.join(OUT, "00_original_as_given.wav"))

info = SR.repair(TAKE, UTT, os.path.join(OUT, "06_final_output.wav"),
                 engine="world", mode="offset", max_st=6.0, tempo_native=True,
                 dump_dir=OUT)
print(json.dumps({k: v for k, v in info.items() if k != "dump_dir"},
                 ensure_ascii=False, indent=2))

# ---------------------------------------------------------------- plot
d = np.load(os.path.join(OUT, "03_f0_analysis.npz"))
f0, t, voiced, tgt = d["f0_hz"], d["t_sec"], d["voiced"], d["target_hz"]
fld = d["offset_field_st"]

row = []
with open(os.path.join(OUT, "02_mora_table.csv"), encoding="utf-8") as fh:
    next(fh)
    for ln in fh:
        p = ln.strip().split(",")
        row.append(p)

fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
ax[0].plot(t, f0, lw=0.7, color="tab:blue", label="original F0 (harvest)")
ax[0].plot(t, np.where(voiced, tgt, np.nan), lw=0.7, color="tab:red",
           label="target F0 after correction")
ax[0].set_ylabel("Hz")
ax[0].legend(loc="upper right", fontsize=8)
ax[0].set_title("003_take1  stage 3-4: F0 track and corrected target")

cs = [0.5 * (float(r[1]) + float(r[2])) if r[1] and r[2] else np.nan for r in row]
lv = [float(r[3]) if r[3] else np.nan for r in row]
tv = [float(r[4]) if r[4] else np.nan for r in row]
ax[1].plot(cs, lv, "o-", ms=3, lw=0.8, color="tab:blue", label="your per-mora pitch (st)")
ax[1].plot(cs, tv, "s-", ms=3, lw=0.8, color="tab:red", label="native template (st)")
ax[1].set_ylabel("st (re 100 Hz)")
ax[1].legend(loc="upper right", fontsize=8)
ax[1].set_title("stage 2: per-mora contours (what r_before is computed from)")

ax[2].plot(t, fld, lw=0.8, color="tab:green")
ax[2].axhline(0, color="k", lw=0.5)
ax[2].set_ylabel("correction (st)")
ax[2].set_xlabel("time (s)")
ax[2].set_title("stage 4: smoothed correction field added to F0 (capped at +-6 st)")
fig.tight_layout()
png = os.path.join(OUT, "07_curves.png")
fig.savefig(png, dpi=110)
plt.close(fig)
print(f"plot -> {png}")

print("\n=== files ===")
for f in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, f)
    sz = os.path.getsize(p)
    extra = ""
    if f.endswith(".wav"):
        i = sf.info(p)
        extra = f"  {i.duration:.2f}s {i.samplerate} Hz {i.channels}ch"
    print(f"  {f:34} {sz/1024:8.1f} KB{extra}")
