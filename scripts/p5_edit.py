#!/usr/bin/env python3
"""P5: symbolic prosody surgery (Route F).

Waveform editing is what failed. Here everything happens on three sequences:
    P (phonemes)  D (per-phoneme duration, ms)  F0 (per-phoneme Hz)

Steps
  1. P_user  = greedy CTC decode of the recording  (what the learner ACTUALLY said)
  2. P_target= pyopenjtalk phones of the correct text
  3. align P_user to P_target -> equal / substitute / insert / delete
  4. build the edited sequences:
        equal      keep the learner's own D and F0
        substitute keep the learner's timing slot, use the target phone
        deleted    (learner dropped a mora) insert it with dur = HGB_expect * g,
                   F0 interpolated across the gap
        inserted   (learner added a vowel) remove it
  5. return (P_edited, D_edited, F0_edited) ready for FastSpeech2's bypass

No audio is ever cut or spliced.
"""
import argparse
import difflib
import json
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from align_phones import load_model, mel_of, ctc_viterbi  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

PAUSE = {"sil", "pau"}


def greedy_phones(wav, ckpt):
    """Phone sequence the model hears, without forcing any target text."""
    model, vocab, down = load_model(ckpt)
    inv = {v: k for k, v in vocab.items()}
    x = mel_of(wav).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    idx = logits[0].argmax(-1).cpu().numpy()
    out, prev = [], -1
    for k in idx:
        k = int(k)
        if k != prev and k != 0:
            out.append(inv[k])
        prev = k
    return out, float(logits.softmax(-1).max(-1).values.mean())


def user_prosody(wav, phones, ckpt):
    """Align the given phone sequence to the audio and return D and F0 per phone."""
    import parselmouth
    import soundfile as sf
    model, vocab, down = load_model(ckpt)
    idx = [vocab[p] for p in phones]
    x = mel_of(wav).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    path, score = ctc_viterbi(lp, idx)
    fdur = (160 * down) / 16000
    T = len(path)
    cent = []
    for i in range(len(phones)):
        fr = np.where(path == i)[0]
        cent.append(float(fr.mean()) if fr.size else np.nan)
    cent = np.array(cent)
    good = ~np.isnan(cent)
    if good.sum() >= 2:
        cent = np.interp(np.arange(len(phones)), np.where(good)[0], cent[good])
    b = np.empty(len(phones) + 1)
    b[0], b[-1] = 0, T
    for i in range(len(phones) - 1):
        b[i + 1] = 0.5 * (cent[i] + cent[i + 1])
    b = np.maximum.accumulate(np.clip(b, 0, T)) * fdur

    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=60, pitch_ceiling=400, time_step=0.01)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    d, hz = [], []
    for i in range(len(phones)):
        d.append((b[i + 1] - b[i]) * 1000)
        m = (xs >= b[i]) & (xs < b[i + 1]) & (f0 > 0)
        hz.append(float(np.median(f0[m])) if m.sum() >= 3 else 0.0)
    return np.array(d), np.array(hz), list(b)


def expected_ms(text, spk="jvs001"):
    import joblib
    import pandas as pd
    from pitch_transfer import predict
    md = os.path.join(AC, "dataset", "prosody_model")
    vocab = json.load(open(os.path.join(md, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(md, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(md, "dur.joblib"))
    f0m = joblib.load(os.path.join(md, "f0.joblib"))
    spk_stats = pd.read_parquet(os.path.join(AC, "dataset", "speakers.parquet"))
    preds, _ = predict(phones_from_text(text), vocab, meta, dur, f0m, spk_stats, spk)
    return [p["dur_ms"] for p in preds]


def surgery(wav, text, ckpt, spk="jvs001", verbose=True, min_ms=35.0, long_factor=2.5):
    """Duration surgery on the forced alignment.

    Greedy decoding of accented speech produces substitution noise (m->w, s->z, ...),
    so the edited sequence is always the TARGET sequence and only the timing is
    repaired:
        phoneme < min_ms           -> the learner did not realise it; give it the
                                      prosody model's expected duration x learner tempo
        phoneme > long_factor      -> the learner stretched/inserted a vowel; pull it
                                      back to the expected duration
        otherwise                  -> keep the learner's own realisation (this is what
                                      "preserve the performance" means)
    """
    p_user, conf = greedy_phones(wav, ckpt)
    p_tgt = [p["phone"] for p in phones_from_text(text)]
    d_user, f0_user, bounds = user_prosody(wav, p_tgt, ckpt)
    exp = expected_ms(text, spk)
    if verbose:
        print(f"greedy confidence {conf:.3f}  greedy_len={len(p_user)} target_len={len(p_tgt)}")

    ratio = [d / e for d, e, ph in zip(d_user, exp, p_tgt)
             if ph not in PAUSE and e > 10 and d > 0]
    g = float(np.median(ratio)) if ratio else 1.0

    P = list(p_tgt)
    D, F0, ops = [], [], []
    for i, ph in enumerate(p_tgt):
        d, hz, e = float(d_user[i]), float(f0_user[i]), float(exp[i])
        if ph in PAUSE:
            D.append(d)
            F0.append(hz)
            continue
        if d < min_ms:
            nd = e * g
            D.append(nd)
            F0.append(hz if hz > 0 else (F0[-1] if F0 and F0[-1] > 0 else 0.0))
            ops.append(("restored(missing_mora)", ph, round(d, 1), round(nd, 1)))
        elif e > 10 and d > long_factor * e * g:
            nd = e * g
            D.append(nd)
            F0.append(hz)
            ops.append(("shortened(over_long)", ph, round(d, 1), round(nd, 1)))
        else:
            D.append(d)
            F0.append(hz)

    D = np.array(D, dtype=float)
    F0 = np.array(F0, dtype=float)
    # smooth F0 steps at every edit boundary (20-30 ms worth of phoneme context)
    changed = {i for i in range(len(P)) if any(
        o[0].startswith(("restored", "shortened")) and o[1] == P[i] for o in ops)}
    for k in sorted(changed):
        lo, hi = max(0, k - 1), min(len(F0) - 1, k + 1)
        vals = [F0[j] for j in range(lo, hi + 1) if F0[j] > 0]
        if len(vals) >= 2 and F0[k] > 0:
            F0[k] = float(np.median(vals))

    if verbose:
        print(f"tempo factor g={g:.2f}   edits={len(ops)}")
        for o in ops:
            print(f"  {o[0]:24} {o[1]:4} {o[2]:7.1f} -> {o[3]:7.1f} ms")
    return {"phones": P, "dur_ms": D.round(1).tolist(), "f0_hz": F0.round(1).tolist(),
            "ops": ops, "g": round(g, 3), "greedy": p_user,
            "bounds": [round(b, 3) for b in bounds]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model_d1.pt"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = surgery(args.wav, args.text, args.ckpt)
    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("written ->", args.out)


if __name__ == "__main__":
    main()
