#!/usr/bin/env python3
"""Add a mora-level pitch-span array to the style DB (needed by the API's style scaling).

For each speaker: mean over the 20 parallel100 utterances of (p90 - p10) of the mora-median
F0 contour (semitones). jvs058 should come out ~12.94 st (matches the ad-hoc measurement).
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402

DB = os.path.join(AC, "dataset", "jvs100_style_vectors.npz")


def _span_one(spk):
    base = os.path.join(jp.JVS, spk, "parallel100")
    vals = []
    for u in sorted(jp.transcripts("parallel100"))[:20]:
        lab = os.path.join(base, "lab", "mon", f"{u}.lab")
        wav = os.path.join(base, "wav24kHz16bit", f"{u}.wav")
        if not (os.path.exists(lab) and os.path.exists(wav)):
            continue
        y, sr = ESP._load_wav(wav)
        groups = jp.group_morae(jp.read_mon(lab))
        f0, t = ESP._f0_track(y, sr)
        ms = ESP._mora_st_from_frames(f0, t, groups)
        ms = ms[np.isfinite(ms)]
        if ms.size >= 5:
            vals.append(float(np.percentile(ms, 90) - np.percentile(ms, 10)))
    return spk, (float(np.mean(vals)) if vals else float("nan"))


def main():
    from concurrent.futures import ProcessPoolExecutor
    db = np.load(DB, allow_pickle=True)
    ids = [str(x) for x in db["speaker_ids"]]
    workers = int(os.environ.get("PROFILE_WORKERS", "10"))
    print("speakers", len(ids), "workers", workers, flush=True)
    spans = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for spk, v in ex.map(_span_one, ids):
            spans[spk] = v
    arr = np.array([spans[s] for s in ids], dtype="float64")
    print("mora_span_st: min %.2f  median %.2f  max %.2f  nan %d"
          % (np.nanmin(arr), np.nanmedian(arr), np.nanmax(arr), int(np.isnan(arr).sum())))
    if "jvs058" in ids:
        print("jvs058:", round(float(arr[ids.index("jvs058")]), 2))
    data = {k: db[k] for k in db.files}
    data["mora_span_st"] = arr
    np.savez(DB, **data)
    print("updated", DB)


if __name__ == "__main__":
    main()
