#!/usr/bin/env python3
"""Where do the spikes come from? BigVGAN applied to (a) raw WORLD synth, (b) blended v6."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
tgt = np.concatenate([predict_sentence_contour(t) for t in parts])
tgt = tgt - np.nanmedian(tgt)

for tag, rel in (("raw world (dump)", "samples/long1/_dump365/05_after_world_pitch.wav"),
                 ("blended world v6", "samples/long1/long13_v6.wav")):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    print(f"\n{tag}: length {len(y)/sr:.2f}s peak {np.abs(y).max():.4f}")
    uv = SR._bigvgan_resynth(y, sr)
    n = min(len(uv), len(y))
    uv = uv[:n]
    big = np.where(np.abs(uv) > 0.1)[0]
    print(f"  BigVGAN peak {np.abs(uv).max():.4f}  count>0.1 {len(big)}"
          + (f" first at {big[:5]/sr}" if len(big) else ""))
    out = f"/tmp/bg_{os.path.basename(rel)}"
    sf.write(out, uv.astype("float32"), sr)
    p = jp.prepare_learner_audio(out)
    v = jp.mora_f0_st(p, groups)
    ok = np.isfinite(v)
    r = float(np.corrcoef(v[ok] - np.nanmean(v[ok]), tgt[ok])[0, 1]) if ok.sum() > 5 else float("nan")
    print(f"  pipeline-style r vs target: {r:+.3f}")
