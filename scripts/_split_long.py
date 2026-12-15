#!/usr/bin/env python3
"""Repair a long recording by splitting it on the pause and repairing each sentence.

sentence_repair assumes one utterance = one text = one alignment whose mora count matches
the predicted contour. A 26 s file with two sentences cannot be treated as a single unit, so
the recording is cut at the pause between the two ASR segments, each part is repaired against
its own text, and the pieces are joined back.

Before spending time on synthesis, check the cheap fact first: does the CTC alignment of
each part produce exactly as many morae as the predicted contour has? If not, the text or the
boundaries are wrong and nothing downstream can be trusted.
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
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

SRC = os.path.join(AC, "samples", "long1", "long13.wav")
OUT = os.path.join(AC, "samples", "long1")
PARTS = [
    ("part1", 0.24, 16.88,
     "既に精神を提出していて、今日は追加書類をお持ちの方は、番号蓋を取り直さずに、"
     "左側の追加書類受付へお進みください。"),
    ("part2", 17.52, 25.14,
     "前回の受付票と追加の書類を係員へお渡しください。"),
]

y, sr = sf.read(SRC, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)

# find the quietest point between the two ASR segments -> the true cut
a, b = int(15.5 * sr), int(18.0 * sr)
env_hop = int(sr * 0.01)
seg = y[a:b]
m = len(seg) // env_hop
env = np.sqrt((seg[:m * env_hop].reshape(m, env_hop) ** 2).mean(axis=1)) + 1e-12
cut = a / sr + int(np.argmin(env)) * 0.01
print(f"lowest-energy point between segments: {cut:.2f}s (energy "
      f"{20*np.log10(env.min()):.1f} dBFS)")

manifest = []
for name, t0, t1, text in PARTS:
    s0, s1 = int(t0 * sr), int(t1 * sr)
    seg_y = y[s0:s1]
    wav = os.path.join(OUT, f"{name}.wav")
    sf.write(wav, seg_y.astype("float32"), sr)
    pred = predict_sentence_contour(text)
    prep = jp.prepare_learner_audio(wav)
    spans, score = SR.align(prep, text, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    print(f"\n{name}: {t1-t0:.2f}s  text {len(text)} chars")
    print(f"  CTC score {score:.2f}  aligned morae {len(groups)}  "
          f"predicted contour {len(pred)}  "
          f"{'MATCH' if len(groups)==len(pred) else 'MISMATCH'}")
    manifest.append({"name": name, "t0": t0, "t1": t1, "text": text,
                     "morae": len(groups), "pred": int(len(pred)),
                     "match": len(groups) == len(pred), "wav": wav})

json.dump(manifest, open(os.path.join(OUT, "parts.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n  manifest -> parts.json")
