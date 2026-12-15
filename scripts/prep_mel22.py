#!/usr/bin/env python3
"""P3-a: 22.05 kHz log-mel cache for the FastSpeech2 acoustic model.

Must match the vocoder's expectation (BigVGAN 22 kHz / Seed-VC HIFT):
n_fft 1024, win 1024, hop 256, 80 mels, fmin 0, fmax Nyquist, log(clamp(1e-5)).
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
OUT = os.path.join(AC, "dataset", "mel22")
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80

mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)


def one(row):
    utt = row["utt_id"].replace("/", "_")
    dst = os.path.join(OUT, utt + ".npy")
    if os.path.exists(dst):
        return 0
    y, sr = sf.read(row["wav"], dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    t = torch.from_numpy(y).unsqueeze(0)
    if sr != SR:
        t = torchaudio.functional.resample(t, sr, SR)
    m = torch.log(mel_tf(t).squeeze(0).clamp_min(1e-5))
    np.save(dst, m.numpy().astype("float16"))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(CT, "manifest.jsonl"),
                                        encoding="utf-8")]
    print(f"utterances={len(rows)} workers={args.workers}")
    done = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for i, n in enumerate(ex.map(one, rows, chunksize=16), 1):
            done += n
            if i % 1000 == 0:
                print(f"  {i}/{len(rows)} written={done}", flush=True)
    print(f"done. cached={done} dir={OUT}")


if __name__ == "__main__":
    main()
