#!/usr/bin/env python3
"""Mora-level repair with prosody matching.

Replaces only the words the learner got wrong with TTS audio of the same words, while
keeping the learner's own tempo, pauses and everything else untouched.

Three things make the seam disappear:
  1. EXACT fill     the replacement is forced to exactly the learner span's samples
                    (the earlier bug: it was shorter, so the tail of the original
                    stayed and both were heard)
  2. pitch match    the TTS segment is pitched to the learner's local F0 so it sits in
                    the same register (formant preserved)
  3. loudness match the segment RMS is matched to the local learner RMS
"""
import os
import subprocess
import tempfile

import numpy as np
import parselmouth
import soundfile as sf


def local_f0(y, sr, t0, t1, pad=0.15):
    a = max(0.0, t0 - pad)
    b = min(len(y) / sr, t1 + pad)
    seg = y[int(a * sr):int(b * sr)]
    if len(seg) < int(0.05 * sr):
        return None
    p = parselmouth.Sound(seg.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=60, pitch_ceiling=400, time_step=0.01)
    v = p.selected_array["frequency"]
    v = v[v > 0]
    return float(np.median(v)) if v.size > 5 else None


def rms(x):
    return float(np.sqrt(np.mean(x.astype("float64") ** 2)) + 1e-12)


def rubberband(y, sr, tempo=1.0, pitch=1.0):
    if abs(tempo - 1.0) < 0.01 and abs(pitch - 1.0) < 0.01:
        return y
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
        sf.write(a, y, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a, "-filter:a",
                        f"rubberband=tempo={tempo:.6f}:pitch={pitch:.6f}"
                        f":formant=preserved:pitchq=quality:window=long", b], check=True)
        out, _ = sf.read(b, dtype="float32")
    return out


def fit_len(seg, n, sr=None):
    """Force a segment to exactly n samples using rubberband (NOT a phase vocoder —
    librosa's time_stretch produced audible artefacts and was the cause of the
    "inhuman" sounding replacements)."""
    if len(seg) == n:
        return seg.astype("float32")
    if len(seg) < 32:
        return np.resize(seg, n).astype("float32")
    if sr is None:
        sr = 16000
    ratio = n / float(len(seg))          # >1 = longer
    out = rubberband(seg, sr, tempo=1.0 / ratio, pitch=1.0)
    if len(out) != n:
        out = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(out)), out)
    return out.astype("float32")


def trim_span(y, sr, t0, t1, frame=0.02, rel=0.08):
    """Shrink a span to the actually-voiced part (ASR spans often include silence)."""
    a, b = int(t0 * sr), int(t1 * sr)
    if b - a < int(0.05 * sr):
        return t0, t1
    seg = y[a:b]
    n = max(1, int(frame * sr))
    nf = len(seg) // n
    if nf < 2:
        return t0, t1
    e = np.array([rms(seg[i * n:(i + 1) * n]) for i in range(nf)])
    thr = max(e.max() * rel, 1e-4)
    idx = np.where(e > thr)[0]
    if idx.size == 0:
        return t0, t1
    a2 = a + idx[0] * n
    b2 = a + (idx[-1] + 1) * n
    return a2 / sr, b2 / sr


def repair(learner_wav, l_spans, tts_wav, t_spans, idxs, out_wav,
           pitch_match=True, loud_match=True, xfade=0.015, max_stretch=1.5,
           preserve_total=True):
    import librosa

    y, sr = sf.read(learner_wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    ty, tsr = sf.read(tts_wav, dtype="float32")
    if ty.ndim > 1:
        ty = ty.mean(axis=1)
    if tsr != sr:
        ty = librosa.resample(ty, orig_sr=tsr, target_sr=sr)

    y = y.copy()
    info = []
    edits = []
    for i in sorted(set(idxs)):
        if i >= len(l_spans) or i >= len(t_spans):
            continue
        l0, l1 = l_spans[i][0], l_spans[i][1]
        t0, t1 = t_spans[i][0], t_spans[i][1]
        l0, l1 = trim_span(y, sr, l0, l1)      # drop silence at the edges
        n = int(round((l1 - l0) * sr))
        if n < 128 or (t1 - t0) < 0.03:
            continue
        seg = ty[int(t0 * sr):int(t1 * sr)].copy()
        if len(seg) < 64:
            continue

        rec = {"token": i, "kana": l_spans[i][2] if len(l_spans[i]) > 2 else "",
               "span": [round(l0, 3), round(l1, 3)],
               "learner_ms": round(n / sr * 1000), "tts_ms": round(len(seg) / sr * 1000)}

        # --- pitch match to the learner's local register
        if pitch_match:
            f_src = local_f0(seg, sr, 0.0, len(seg) / sr, pad=0.0)
            f_tgt = local_f0(y, sr, l0, l1)
            if f_src and f_tgt:
                ratio = float(np.clip(f_tgt / f_src, 0.89, 1.12))  # at most ~2 semitones
                if abs(ratio - 1.0) > 0.02:
                    seg = rubberband(seg, sr, tempo=1.0, pitch=ratio)
                rec["pitch_ratio"] = round(ratio, 3)
                rec["f0_tts"] = round(f_src, 1)
                rec["f0_learner"] = round(f_tgt, 1)

        # --- bring it into the learner's slot, but never stretch past max_stretch;
        #     any surplus time is removed (the rest of the sentence shifts earlier)
        natural = len(seg)
        target_n = min(n, int(natural * max_stretch))
        seg = fit_len(seg, target_n, sr)
        rec["fit_ms"] = round(target_n / sr * 1000)
        rec["shortened_ms"] = round((n - target_n) / sr * 1000)

        # --- loudness match to the local learner level
        if loud_match:
            lv = rms(y[max(0, int(l0 * sr) - int(0.1 * sr)):int(l1 * sr)])
            sv = rms(seg)
            g = float(np.clip(lv / sv, 0.5, 2.0))
            seg = seg * g
            rec["gain"] = round(g, 3)

        # --- fade the replacement's own edges (25 ms) to avoid clicks
        k = max(16, min(int(0.025 * sr), target_n // 3))
        ramp = np.linspace(0.0, 1.0, k, dtype="float32")
        seg[:k] *= ramp
        seg[-k:] *= ramp[::-1]

        edits.append((l0, l1, seg, max(0, n - target_n)))
        info.append(rec)

    if not edits:
        sf.write(out_wav, y, sr)
        return out_wav, info

    parts, cursor = [], 0
    total_freed = 0
    for l0, l1, seg, freed in sorted(edits, key=lambda e: e[0]):
        a, b = int(round(l0 * sr)), int(round(l1 * sr))
        if a < cursor:
            continue
        parts.append(y[cursor:a])
        parts.append(seg)
        # give the time back to the following pause so the utterance keeps its
        # original total length (the learner's tempo is part of their accent)
        if preserve_total and freed > 0:
            parts.append(np.zeros(freed, dtype="float32"))
            total_freed += freed
        cursor = b
    parts.append(y[cursor:])
    out = np.concatenate(parts) if parts else y

    sf.write(out_wav, out, sr)
    if info and total_freed:
        for r in info:
            r["returned_to_pause_ms"] = r.get("shortened_ms", 0)
    return out_wav, info


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True)
    ap.add_argument("--tts", required=True)
    ap.add_argument("--words-json", required=True)
    ap.add_argument("--tts-words-json", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--replace", nargs="+", required=True, help="kana of words to replace")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
    import pitch_transfer_v2 as pt2
    import pyopenjtalk

    spans = pt2.token_spans(args.text)
    lw = list(json.load(open(args.words_json, encoding="utf-8")).values())[0]["words"]
    tw = list(json.load(open(args.tts_words_json, encoding="utf-8")).values())[0]["words"]
    l_sp = pt2.align_words_to_tokens(lw, spans)
    t_sp = pt2.align_words_to_tokens(tw, spans)
    l_t = [[s[0], s[1], spans[i]["kana"]] for i, s in enumerate(l_sp)]
    t_t = [[s[0], s[1], spans[i]["kana"]] for i, s in enumerate(t_sp)]
    idxs = []
    for want in args.replace:
        wk = pyopenjtalk.g2p(want, kana=True)
        for i, s in enumerate(spans):
            if s["kana"] == wk:
                idxs.append(i)
    print("replacing tokens:", [(i, spans[i]["kana"]) for i in idxs])
    _, info = repair(args.learner, l_t, args.tts, t_t, idxs, args.out)
    print(json.dumps(info, ensure_ascii=False, indent=2))
