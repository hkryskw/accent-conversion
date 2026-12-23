#!/usr/bin/env python3
"""Retest the default (now PSOLA) engine on rec15/16/17 and long13; print r before/after."""
import sys

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion")
from accent_api import repair_file  # noqa: E402

cases = [
    ("samples/rec15/rec15.wav", "見て見てあのさあこの飼い主は",
     "samples/rec15/rec15_psola_api.wav"),
    ("samples/rec16/rec16.wav", "見て見て、あのさ、この飼い主は",
     "samples/rec16/rec16_psola_api.wav"),
    ("samples/rec17/rec17.wav", "心からの自信が満ちた",
     "samples/rec17/rec17_psola_api.wav"),
]
for w, t, o in cases:
    info = repair_file(w, t, o)
    print(f"{w}: r {info['r_before']:+.3f} -> {info['r_after']:+.3f}  "
          f"dur {info['final_dur_s']}  style {info.get('style')}", flush=True)

sys.path.insert(0, "scripts")
import sentence_repair as SR  # noqa: E402

parts = [ln.strip() for ln in open("samples/long1/ref.txt", encoding="utf-8")
         if ln.strip()]
info = SR.repair("samples/long1/long13.wav", None,
                 "samples/long1/long13_psola_api.wav",
                 engine="psola", mode="offset", text_parts=parts,
                 strength=0.6, max_shift_st=2.5)
print(f"long13: r {info['r_before']:+.3f} -> {info['r_after']:+.3f}  "
      f"dur {info['final_dur_s']}", flush=True)
print("DONE")
