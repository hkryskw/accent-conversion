#!/usr/bin/env python3
"""Native speaking-rate baseline per JVS parallel sentence.

The prosody model predicts utterance duration with 3.7% MAPE, but for the 100 shared
sentences we can just MEASURE it: every speaker read exactly the same text, so the median
total duration across ~100 narrators is the native rate for that sentence.

Used by sentence_repair --tempo-native to bring a slow learner take closer to native speed
with a pitch-preserving stretch (tempo_align, verified to 0.043 st pitch error).

Note the distinction this does NOT change: slow reading stays legitimate for JUDGEMENT
(see FINDINGS 10.2 -- the low-confidence warning was deliberately removed). Tempo
normalisation is an OUTPUT preference, not a scoring rule.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

OUT = os.path.join(AC, "dataset", "jvs_sentence_duration.json")
N_SPK = 100


def total_duration(lab_path):
    rows = jp.read_mon(lab_path)
    if not rows:
        return None
    return rows[-1][1] - rows[0][0]


def main():
    spks = jp.speakers()[:N_SPK]
    utts = sorted(jp.transcripts().keys())
    print(f"speakers {len(spks)}  sentences {len(utts)}")
    table = {}
    for i, u in enumerate(utts, 1):
        ds = []
        for s in spks:
            p = os.path.join(jp.JVS, s, "parallel100", "lab", "mon", f"{u}.lab")
            if not os.path.exists(p):
                continue
            try:
                d = total_duration(p)
            except Exception:
                continue
            if d and d > 0.3:
                ds.append(d)
        if len(ds) < 20:
            continue
        arr = np.array(ds)
        table[u] = {"n": int(arr.size),
                    "median_s": round(float(np.median(arr)), 3),
                    "p10_s": round(float(np.percentile(arr, 10)), 3),
                    "p90_s": round(float(np.percentile(arr, 90)), 3)}
        if i % 20 == 0:
            print(f"  {i}/{len(utts)}", flush=True)

    json.dump(table, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    ms = np.array([v["median_s"] for v in table.values()])
    print(f"\nsentences with baseline: {len(table)}")
    print(f"native median duration: mean {ms.mean():.2f}s  "
          f"min {ms.min():.2f}s  max {ms.max():.2f}s")
    print(f"-> {OUT}")

    # what does the learner's take look like against its baseline?
    take = os.path.join(AC, "samples", "VOICEACTRESS100_003_standard_take3.wav")
    if os.path.exists(take):
        import soundfile as sf
        d = sf.info(take).duration
        base = table.get("VOICEACTRESS100_003", {}).get("median_s")
        if base:
            print(f"\n学习者的 take3: {d:.2f}s vs 母语中位 {base:.2f}s "
                  f"-> 慢了 {d/base:.2f}x")


if __name__ == "__main__":
    main()
