#!/usr/bin/env python3
"""Shared access to the JVS corpus prosody: transcripts, shipped alignments, F0 contours.

JVS ships `lab/mon` monophone alignments for every utterance, so building a normative
template needs no aligner at all. Only learner recordings need alignment (CTC, below).
"""
import os

import numpy as np
import soundfile as sf

JVS = os.environ.get("JVS_ROOT", "/mnt/d/自研模型/jvs_ver1/jvs_ver1")
AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
VOWELS = {"a", "i", "u", "e", "o", "I", "U"}
MORAFINAL = VOWELS | {"N", "cl"}
PAUSE = {"sil", "pau", "sp"}


def speakers():
    return sorted(d for d in os.listdir(JVS)
                  if d.startswith("jvs") and os.path.isdir(os.path.join(JVS, d)))


def transcripts(kind="parallel100"):
    tr = os.path.join(JVS, "jvs001", kind, "transcripts_utf8.txt")
    out = {}
    with open(tr, encoding="utf-8") as f:
        for ln in f:
            if ":" in ln:
                k, v = ln.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def read_mon(path):
    """[(start_s, end_s, phone)]; JVS writes seconds as decimal, HTK writes 1e-7 ticks."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            p = ln.split()
            if len(p) < 3:
                continue
            if "." in p[0]:
                a, b = float(p[0]), float(p[1])
            else:
                a, b = int(p[0]) / 1e7, int(p[1]) / 1e7
            rows.append((a, b, p[2]))
    return rows


def group_morae(spans):
    """Group (start, end, phone) spans into morae: onset phones + one final phone."""
    groups, cur = [], []
    for a, b, ph in spans:
        if ph in PAUSE:
            continue
        cur.append((a, b, ph))
        if ph in MORAFINAL:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def mora_f0_st(wav, groups, floor=60.0, ceiling=600.0):
    """Per-mora median F0 in semitones re 100 Hz. NaN where unvoiced/short."""
    import parselmouth
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=floor, pitch_ceiling=ceiling, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    out = []
    for g in groups:
        a, b = g[0][0], g[-1][1]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        out.append(12 * np.log2(float(np.median(f0[m])) / 100.0) if m.sum() >= 2 else np.nan)
    return np.array(out)


def contour_from_jvs(spk, utt, kind="parallel100"):
    """Per-mora contour from a JVS speaker's shipped alignment, or None."""
    wav = os.path.join(JVS, spk, kind, "wav24kHz16bit", f"{utt}.wav")
    lab = os.path.join(JVS, spk, kind, "lab", "mon", f"{utt}.lab")
    if not (os.path.exists(wav) and os.path.exists(lab)):
        return None
    g = group_morae(read_mon(lab))
    if len(g) < 3:
        return None
    v = mora_f0_st(wav, g)
    if np.isnan(v).mean() > 0.4:
        return None
    return v


def prepare_learner_audio(src, workdir=None):
    """Any input format -> 16 kHz mono, RMS-normalised to -25 dBFS.

    Two reasons this is mandatory rather than convenient:
      * the CTC aligner was adapted on audio normalised to -25 dBFS, and the user's raw
        takes were ~20 dB quieter than JVS, which alone broke phone decoding;
      * phone recordings arrive as m4a/mp3 at 44.1/48 kHz, which `soundfile` cannot read.
    ffmpeg handles the container/codec, `level_norm` handles gain, so the aligner always
    sees the conditions it was trained for.
    """
    import subprocess
    workdir = workdir or os.path.join(AC, "test_inbox", "out", "_work")
    os.makedirs(workdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(src))[0]
    ext = os.path.splitext(src)[1].lower()

    readable = False
    if ext in (".wav", ".flac"):
        try:
            sf.info(src)
            readable = True
        except Exception:
            readable = False
    if not readable:
        tmp = os.path.join(workdir, f"_dec_{base}.wav")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src,
                            "-ac", "1", "-ar", "16000", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"ffmpeg 无法解码 {src}: {r.stderr.strip()[-300:]}")
        src = tmp

    from level_norm import normalise_file
    out = os.path.join(workdir, f"_norm_{base}.wav")
    normalise_file(src, out)
    return out


def lowfreq_ratio(path, band_low=(100.0, 250.0), band_ref=(250.0, 2000.0)):
    """Energy in 100-250 Hz divided by energy in 250-2000 Hz.

    A cheap symptom test for "the microphone chain is high-passing / denoising away the
    low end". Measured on the same clean material: this ratio collapses when a 180 Hz
    high-pass or a 300-3400 Hz band-limit is applied. The outlier gate now rescues those
    cases (r 0.62 -> 0.93), so this is a *caution*, not a hard failure -- but telling the
    user "your mic is eating the fundamental" is far more actionable than a low score.

    NOT APPLICABLE to high voices. The bands are fixed, so the test implicitly assumes the
    fundamental sits inside 100-250 Hz. Measured on a colleague's take whose F0 is 245 Hz:
    the ratio came out 4.594 versus a "normal" 0.24, because the numerator swallows the
    fundamental while the harmonics that fill the reference band are weak. That produced a
    false "your mic is eating your fundamental" warning. Above HIGH_VOICE_HZ the metric says
    nothing useful, so it returns NaN and callers skip the warning.
    """
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype("float64")
    try:
        import parselmouth
        snd = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr)
        pp = snd.to_pitch(pitch_floor=60, pitch_ceiling=500, time_step=0.01)
        arr = pp.selected_array["frequency"]
        pos = arr[arr > 0]
        med = float(np.median(pos)) if pos.size else float("nan")
        if np.isfinite(med) and med > 180.0:
            return float("nan")
    except Exception:
        pass
    S = np.abs(np.fft.rfft(y)) ** 2
    fr = np.fft.rfftfreq(len(y), 1 / sr)

    def band(lo, hi):
        m = (fr >= lo) & (fr < hi)
        return float(S[m].sum())

    low = band(*band_low)
    ref = band(*band_ref)
    return low / ref if ref > 0 else float("nan")


def contour_from_audio(wav, text, ckpt=None):
    """Per-mora contour for arbitrary speech, aligned with the project's CTC model."""
    import sys
    sys.path.insert(0, os.path.join(AC, "scripts"))
    from align_phones import align
    from prosody_features import phones_from_text

    ckpt = ckpt or os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
    spans, score = align(wav, text, ckpt)
    triples = [(s["start"], s["end"], s["phone"]) for s in spans if s["start"] is not None]
    g = group_morae(triples)
    if not g:
        return None, score
    v = mora_f0_st(wav, g)
    if len(v) != len([p for p in phones_from_text(text) if p["phone"] not in PAUSE]):
        pass  # count check is done by the caller against the template
    return v, score
