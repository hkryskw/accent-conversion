#!/usr/bin/env python3
"""P1-b: precompute log-mel features for the CTC aligner.

9p (/mnt/d) random reads are slow, so we cache every utterance's features once as
float16 .npy next to the manifest. 16 kHz, 25 ms window, 10 ms hop, 80 mels.
"""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import torch
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
CT = os.path.join(AC, "dataset", "ctc")
MEL = os.path.join(CT, "mel")
SR = 16000
N_FFT, HOP, N_MEL = 400, 160, 80

mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MEL, f_min=0, f_max=8000)


def one(row):
    utt = row["utt_id"].replace("/", "_")
    dst = os.path.join(MEL, utt + ".npy")
    if os.path.exists(dst):
        return 0
    y, sr = sf.read(row["wav"], dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    t = torch.from_numpy(y).unsqueeze(0)
    if sr != SR:
        t = torchaudio.functional.resample(t, sr, SR)
    m = mel_tf(t).squeeze(0)
    m = torch.log(m.clamp_min(1e-5))
    np.save(dst, m.numpy().astype("float16"))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(MEL, exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(CT, "manifest.jsonl"), encoding="utf-8")]
    print(f"utterances={len(rows)}  workers={args.workers}")
    done = 0
    # spawn, not fork: torch initialises threads and forked children deadlock
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for i, n in enumerate(ex.map(one, rows, chunksize=16), 1):
            done += n
            if i % 500 == 0:
                print(f"  {i}/{len(rows)}  written={done}", flush=True)
    print(f"done. cached={done} dir={MEL}")


if __name__ == "__main__":
    main()
