import json
import os
import sys

import numpy as np

base = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(base, "scripts"))
import jvs_prosody as jp
import sentence_repair as SR
import evaluate_repair as E

TEXT = json.load(open(os.path.join(base, "my_shadowing_16k/transcripts.json"),
                      encoding="utf-8"))["s01.wav"]
WAV = os.path.join(base, "my_shadowing_16k/s01.wav")
prep = jp.prepare_learner_audio(WAV)
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
nd = E.native_distribution("VOICEACTRESS100_001")
tmpl = E.centre(nd["median"])

variants = ["psola_self", "world_self", "psola_current", "world_current"]
st = {"original": E.centre(E.robust_contour(WAV, groups))}
for name in variants:
    p = os.path.join(base, "samples/s01_variants", name + ".wav")
    st[name] = E.centre(E.robust_contour(p, groups))

print("contour correlations:")
for name in variants:
    r0 = np.corrcoef(st["original"], st[name])[0, 1]
    rt = np.corrcoef(st["template"], st[name])[0, 1] if "template" in st else None
    mad = np.nanmean(np.abs(st["original"] - st[name]))
    print("  %-14s r_vs_original %.3f   mean |d st| %.2f   r_vs_tmpl %.3f"
          % (name, r0, mad, E.pearson(st[name], tmpl)))

# self target -> applied should be exactly zero: dump it
dump = "/tmp/s01_self_check"
os.makedirs(dump, exist_ok=True)
self_st = E.centre(jp.mora_f0_st(prep, groups))
SR.repair(WAV, None, os.path.join(dump, "out.wav"), engine="world", mode="offset",
          text_parts=[TEXT], target_override=self_st, dump_dir=dump,
          strength=0.6, max_shift_st=2.5)
d = np.load(os.path.join(dump, "03_f0_analysis.npz"))
ap = d["offset_field_st"]
print("self-target applied: max |st| = %.6f   nonzero frames = %d / %d"
      % (np.abs(ap).max(), int((np.abs(ap) > 1e-6).sum()), len(ap)))
