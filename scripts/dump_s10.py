#!/usr/bin/env python3
"""Dump s10's phone timeline (where each predicted phone landed) and inspect the tail."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
MODEL_DIR = os.path.join(DS, "prosody_model")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prosody_features import phones_from_text  # noqa: E402
from pitch_transfer import predict  # noqa: E402
import pitch_transfer_v2 as pt2  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "s10.wav"


def main():
    vocab = json.load(open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(MODEL_DIR, "dur.joblib"))
    f0m = joblib.load(os.path.join(MODEL_DIR, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))

    texts = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                           encoding="utf-8"))
    timings = json.load(open(os.path.join(AC, "my_shadowing_16k", "word_timings.json"),
                             encoding="utf-8"))
    text = texts[NAME]
    print("TEXT:", text)

    spans = pt2.token_spans(text)
    print(f"\nTokens ({len(spans)}):")
    for i, s in enumerate(spans):
        print(f"  {i:2d} kana={s['kana']:14} phones={s['phones']}")

    tt = pt2.align_words_to_tokens(timings[NAME]["words"], spans)
    print(f"\nASR words ({len(timings[NAME]['words'])}):")
    for w in timings[NAME]["words"]:
        print(f"  {w['word']:12} {w['start']:5.2f}-{w['end']:5.2f}")

    print("\nToken -> time spans (from kana alignment):")
    for i, (t0, t1, phs) in enumerate(tt):
        flag = "  <-- UNALIGNED" if t0 is None else ""
        print(f"  {spans[i]['kana']:14} {phs}  {t0 if t0 is None else round(t0,2)}-"
              f"{t1 if t1 is None else round(t1,2)}{flag}")

    phones = phones_from_text(text)
    preds, _ = predict(phones, vocab, meta, dur, f0m, spk, "jvs001")
    conv = os.path.join(AC, "baseline_outputs", "bridge_v8_shape", f"conv_{NAME}")
    y, sr = sf.read(conv)
    scale = (len(y) / sr) / timings[NAME]["duration"]
    times, used = pt2.build_phone_times(tt, preds, scale,
                                        full_phones=[p["phone"] for p in phones])
    print(f"\nPhone timeline (scale={scale:.3f}, used={used}/{len(preds)}):")
    for r in times:
        st = r["pred"]["f0_st"] if r["pred"] else None
        print(f"  {r['phone']:4} {r['t0']:6.2f}-{r['t1']:6.2f}s  pred_st={st:+.2f}"
              if st is not None else f"  {r['phone']:4} {r['t0']:6.2f}-{r['t1']:6.2f}s  pred_st=None")


if __name__ == "__main__":
    main()
