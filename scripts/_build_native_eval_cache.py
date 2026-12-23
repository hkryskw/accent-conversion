#!/usr/bin/env python3
"""Build the harvest-based native contour cache for VOICEACTRESS100_001..010.

Same measurement as evaluate_repair.robust_contour (harvest 65-500 Hz, per-mora median,
octave outliers >12 st dropped). Parallel over (sentence, speaker) pairs.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402

CACHE = os.path.join(AC, "dataset", "native_eval_cache")
UTTS = [f"VOICEACTRESS100_{i:03d}" for i in range(1, 11)]


def _contour_of(wav, lab):
    groups = jp.group_morae(jp.read_mon(lab))
    y, sr = ESP._load_wav(wav)
    f0, t = ESP._f0_track(y, sr)
    st = ESP._mora_st_from_frames(f0, t, groups)
    if np.isfinite(st).any():
        med = float(np.nanmedian(st))
        st[np.abs(st - med) > 12.0] = np.nan
    return st


def _task(args):
    utt, spk = args
    base = os.path.join(jp.JVS, spk, "parallel100")
    wav = os.path.join(base, "wav24kHz16bit", f"{utt}.wav")
    lab = os.path.join(base, "lab", "mon", f"{utt}.lab")
    if not (os.path.exists(wav) and os.path.exists(lab)):
        return utt, spk, None
    try:
        return utt, spk, _contour_of(wav, lab)
    except Exception:
        return utt, spk, None


def main():
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(CACHE, exist_ok=True)
    spks = jp.speakers()[:100]
    tasks = [(u, s) for u in UTTS for s in spks]
    by_utt = {u: {} for u in UTTS}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NATIVE_WORKERS", "10"))) as ex:
        for i, (utt, spk, st) in enumerate(ex.map(_task, tasks, chunksize=8)):
            if st is not None:
                by_utt[utt][spk] = st
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(tasks)}", flush=True)
    for utt in UTTS:
        d = by_utt[utt]
        if not d:
            print(utt, "NO DATA")
            continue
        ids = list(d)
        T = max(len(v) for v in d.values())
        mat = np.full((len(ids), T), np.nan)
        for k, spk in enumerate(ids):
            mat[k, :len(d[spk])] = d[spk]
        np.savez(os.path.join(CACHE, f"{utt}_harvest.npz"),
                 speakers=np.array(ids), contours=mat,
                 lengths=np.array([len(d[s]) for s in ids]))
        print(utt, len(ids), "speakers, lengths", sorted(set(len(d[s]) for s in ids)))


if __name__ == "__main__":
    main()
