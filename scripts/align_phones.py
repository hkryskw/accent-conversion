#!/usr/bin/env python3
"""P1-d: phoneme-level forced alignment for arbitrary audio + text.

Uses the JVS-trained CTC model and torchaudio's forced_align (Viterbi over the CTC
lattice), so the result is a per-phoneme time boundary, not an ASR word guess.
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from prosody_features import phones_from_text  # noqa: E402

SR = 16000
N_FFT, HOP, N_MEL = 400, 160, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MEL, f_min=0, f_max=8000)


_CMVN = False      # set by load_model(): models trained with --cmvn need the same
                   # per-utterance mean removal at inference


def load_model(ckpt):
    from train_ctc import CTCNet
    global _CMVN
    ck = torch.load(ckpt, map_location="cpu")
    m = CTCNet(len(ck["vocab"]) + 1, ck["hid"], ck.get("down", 4))
    m.load_state_dict(ck["model"])
    m.eval()
    _CMVN = bool(ck.get("cmvn", False))
    return m, {p: i + 1 for i, p in enumerate(ck["vocab"])}, ck.get("down", 4)


def mel_of(wav):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    t = torch.from_numpy(y).unsqueeze(0)
    if sr != SR:
        t = torchaudio.functional.resample(t, sr, SR)
    m = torch.log(mel_tf(t).squeeze(0).clamp_min(1e-5))
    if _CMVN:
        m = m - m.mean()
    return m.transpose(0, 1)          # (T, 80)


def ctc_viterbi(log_probs, targets):
    """Best CTC path. Returns (per-frame target index or -1 for blank, total score).

    Implemented directly instead of torchaudio.functional.forced_align because that
    API's return semantics are ambiguous across versions (it handed back class ids
    rather than target positions, which silently wrecked the alignment).
    """
    T, C = log_probs.shape
    N = len(targets)
    S = 2 * N + 1
    neg = -1e9
    emit = np.full(S, 0, dtype=np.int64)
    for s in range(S):
        emit[s] = 0 if s % 2 == 0 else targets[(s - 1) // 2]
    lp = log_probs
    dp = np.full((T, S), neg, dtype=np.float64)
    bk = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = lp[0, 0]
    if S > 1:
        dp[0, 1] = lp[0, emit[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], s
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], s - 1
            if s >= 2:
                # skipping a state is only allowed when it is a blank or the two
                # adjacent targets differ (so repeated phonemes keep both)
                skip_ok = (s % 2 == 0) or (emit[s] != emit[s - 2])
                if skip_ok and dp[t - 1, s - 2] > best:
                    best, arg = dp[t - 1, s - 2], s - 2
            dp[t, s] = best + lp[t, emit[s]]
            bk[t, s] = arg
    end = S - 1 if (S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2]) else S - 2
    score = float(dp[T - 1, end])
    path = np.zeros(T, dtype=np.int32)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = -1 if s % 2 == 0 else (s - 1) // 2
        s = bk[t, s] if t > 0 else 0
    return path, score


def align(wav, text, ckpt=None):
    ckpt = ckpt or os.path.join(AC, "dataset", "ctc", "ctc_model.pt")
    model, vocab, down = load_model(ckpt)
    phones = [p["phone"] for p in phones_from_text(text)]
    idx = [vocab.get(p) for p in phones]
    if any(i is None for i in idx):
        bad = {p for p, i in zip(phones, idx) if i is None}
        raise SystemExit(f"phones not in CTC vocab: {bad}")
    x = mel_of(wav).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()   # (T/4, C)
    path, score = ctc_viterbi(lp, idx)
    frame_dur = (HOP * down) / SR
    T = len(path)
    N = len(phones)

    # A well-trained CTC model emits sharp spikes (often 1-2 frames per phoneme), so
    # the frames assigned to a phoneme are its CENTRE, not its extent. Boundaries are
    # the midpoints between consecutive phoneme centres.
    spikes = []
    for t_i in range(N):
        fr = np.where(path == t_i)[0]
        spikes.append(float(fr.mean()) if fr.size else np.nan)
    spikes = np.array(spikes, dtype=float)
    good = ~np.isnan(spikes)
    if good.sum() < 2:
        return [{"phone": p, "start": None, "end": None} for p in phones], score
    spikes = np.interp(np.arange(N), np.where(good)[0], spikes[good])
    bounds = np.empty(N + 1)
    bounds[0] = 0.0
    bounds[-1] = float(T)
    for i in range(N - 1):
        bounds[i + 1] = 0.5 * (spikes[i] + spikes[i + 1])
    bounds = np.clip(bounds, 0, T)
    bounds = np.maximum.accumulate(bounds)

    spans = []
    for t_i, ph in enumerate(phones):
        spans.append({"phone": ph,
                      "start": round(float(bounds[t_i]) * frame_dur, 3),
                      "end": round(float(bounds[t_i + 1]) * frame_dur, 3)})
    return spans, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model.pt"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    spans, score = align(args.wav, args.text, args.ckpt)
    print(f"score={score:.2f}  n_phones={len(spans)}")
    for s in spans:
        print(f"  {s['phone']:4} {s['start']} - {s['end']}")
    if args.out:
        json.dump({"spans": spans, "score": score}, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
