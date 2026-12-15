#!/usr/bin/env python3
"""Dump JVS 24 kHz (wave, mel) pairs as per-utterance h5 for ParallelWaveGAN.

Mel config must match the ESPnet JSUT FastSpeech2 frontend exactly:
fs 24000, n_fft 2048, win 1200, hop 300, 80 mels, fmin 80, fmax 7600, log.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor

import h5py
import librosa
import numpy as np
import soundfile as sf


def logmelfilterbank(x, fs, hop_size, win_length, fft_size, fmin, fmax, num_mels,
                     sampling_rate=None, use_out_asvfeats=False):
    """Same computation as parallel_wavegan/bin/preprocess.py (log mel, power 1)."""
    mel = librosa.feature.melspectrogram(
        y=x, sr=fs, n_fft=fft_size, hop_length=hop_size, win_length=win_length,
        window="hann", center=True, pad_mode="reflect", power=1.0,
        n_mels=num_mels, fmin=fmin, fmax=fmax, norm="slaney", htk=False,
    )
    return np.log(np.maximum(mel, 1.0e-10)).T.astype(np.float32)

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
OUT = "/mnt/d/自研模型/accent-conversion/dataset/pwg_jvs"
FS, N_FFT, WIN, HOP, N_MEL, FMIN, FMAX = 24000, 2048, 1200, 300, 80, 80, 7600


def one(job):
    spk, subset, utt, split, out_root = job
    wav = os.path.join(ROOT, spk, subset, "wav24kHz16bit", utt + ".wav")
    dst_dir = os.path.join(out_root, split)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, f"{spk}_{subset}_{utt}.h5")
    if os.path.exists(dst):
        return 0
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    mel = logmelfilterbank(y, sr, hop_size=HOP, win_length=WIN, fft_size=N_FFT,
                           fmin=FMIN, fmax=FMAX, num_mels=N_MEL,
                           sampling_rate=FS, use_out_asvfeats=False)
    with h5py.File(dst, "w") as f:
        f.create_dataset("wave", data=y.astype(np.float32))
        f.create_dataset("feats", data=mel.astype(np.float32))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--male-only", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    male = set()
    if args.male_only:
        for line in open("/mnt/d/自研模型/jvs_ver1/jvs_ver1/gender_f0range.txt",
                         encoding="utf-8"):
            p = line.split()
            if len(p) >= 2 and p[0].startswith("jvs") and p[1] == "M":
                male.add(p[0])
        print(f"male speakers: {len(male)}")

    jobs = []
    for spk in sorted(glob.glob(os.path.join(ROOT, "jvs*"))):
        s = os.path.basename(spk)
        if args.male_only and s not in male:
            continue
        for subset in ("parallel100", "nonpara30"):
            for lab in glob.glob(os.path.join(spk, subset, "lab", "mon", "*.lab")):
                utt = os.path.basename(lab)[:-4]
                jobs.append((s, subset, utt, "unused"))
    random.seed(0)
    random.shuffle(jobs)
    jobs = jobs[: args.n]
    split_at = int(len(jobs) * 0.97)
    jobs = [(a, b, c, "train_nodev" if i < split_at else "dev", args.out)
            for i, (a, b, c, _) in enumerate(jobs)]

    for sp in ("train_nodev", "dev"):
        os.makedirs(os.path.join(args.out, sp), exist_ok=True)
    print(f"dumping {len(jobs)} utterances to {args.out}")

    done = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for i, n in enumerate(ex.map(one, jobs, chunksize=8), 1):
            done += n
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} written={done}", flush=True)
    print("done", done)
    json.dump({"train": sum(1 for j in jobs if j[3] == "train_nodev"),
               "dev": sum(1 for j in jobs if j[3] == "dev")},
              open(os.path.join(args.out, "counts.json"), "w"))


if __name__ == "__main__":
    main()
