#!/usr/bin/env python3
"""Time-Domain PSOLA pitch modification: change F0 by moving original waveform grains.

Why this instead of WORLD
-------------------------
WORLD re-estimates the spectral envelope and resynthesises; measured side effects on this
material were audible roughness and a slightly dull timbre (the user's words: "有毛刺、
有点略微发闷"). TD-PSOLA never re-estimates anything: it places *grains of the original
waveform* at new pitch-mark positions, so formants, noise, and every fine detail ride along
with the grains.

Acceptance without ears
-----------------------
The decisive test is the IDENTITY case: ask for target F0 == source F0. A transparent engine
must then return the original waveform almost exactly (PSOLA with unchanged period is just
Hann-windowed overlap-add at the same spacing, which sums to unity). If identity is
near-perfect, any remaining artefact in a modified take comes from the pitch change itself,
not from the engine. WORLD cannot pass this test; PSOLA should.

Unvoiced material is copied sample-exactly, never resynthesised.
"""
import numpy as np


def f0_per_sample(f0_frames, frame_period_s, n_samples, sr):
    """Broadcast per-frame F0 to per-sample by linear interpolation (0 = unvoiced)."""
    f0 = np.asarray(f0_frames, dtype=float)
    if f0.size == 0:
        return np.zeros(n_samples)
    t_frames = np.arange(f0.size) * frame_period_s
    t_samples = np.arange(n_samples) / sr
    out = np.interp(t_samples, t_frames, f0, left=f0[0], right=f0[-1])
    # frames explicitly 0 (unvoiced) must stay 0: interpolating across them would fake
    # pitch in consonants. Restore by nearest-frame rule.
    idx = np.clip((t_samples / frame_period_s).astype(int), 0, f0.size - 1)
    out[f0[idx] <= 0] = 0.0
    return out


def pitch_marks(f0_sp, sr, f0_floor=50.0):
    """Sample indices of pitch marks for the voiced runs of `f0_sp`."""
    voiced = f0_sp > f0_floor
    marks = []
    n = len(f0_sp)
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        pos = float(i)
        while pos < j - 1:
            marks.append(int(pos))
            period = sr / max(f0_sp[int(pos)], f0_floor)
            pos += max(period, 2.0)
        i = j
    return np.array(sorted(set(marks)), dtype=int), voiced


def refine_marks(y, marks, sr, f0_at, tol_ratio=0.35):
    """Snap each pitch mark to the nearest local energy peak of the waveform.

    Marks derived by integrating a frame-wise F0 are NOT glottal epochs: they drift a few
    samples per period, so consecutive grains overlap out of phase and partially cancel.
    That is exactly what produced the "glued / phlegmy" quality the listener reported, and
    an identity test cannot reveal it (with zero displacement, grains land on their own
    marks and reconstruct perfectly).
    Snapping to the local |y| maximum within +-tol_ratio of a period re-aligns the grains
    to the same phase of each glottal cycle.
    """
    y = np.asarray(y, dtype=np.float64)
    out = []
    n = len(y)
    for m in marks:
        f = f0_at[min(max(m, 0), n - 1)]
        per = sr / f if f > 50 else sr / 120.0
        h = max(2, int(tol_ratio * per))
        a, b = max(0, m - h), min(n, m + h + 1)
        if b <= a:
            out.append(int(m))
            continue
        out.append(a + int(np.argmax(np.abs(y[a:b]))))
    # keep strictly increasing so grains never invert order
    fixed, prev = [], -1
    for m in out:
        if m <= prev:
            m = prev + 1
        fixed.append(m)
        prev = m
    return np.array(fixed, dtype=int)


def psola(y, sr, f0_sp, target_f0_sp, floor=50.0, refine=False):
    """refine=False is the only usable mode so far.

    A naive "snap to the local |y| peak" refinement was tried and made things WORSE: it
    moved the analysis marks but not the synthesis grid, so consecutive grains came from
    different phases of the glottal cycle and partially cancelled (identity corr fell from
    1.00000 to -0.15025, SNR -3.6 dB). Real epoch detection needs consistent polarity
    tracking across cycles, which this quick snap does not do. Left as a documented dead
    end rather than silently dropped.
    """
    """Resynthesise `y` with F0 replaced by `target_f0_sp` (same length, same timing).

    Processing is PER VOICED RUN. An earlier version walked the output marks continuously
    across the whole file; after every unvoiced gap the mark-to-grain correspondence was
    offset, which destroyed the reconstruction (identity correlation 0.43 on real speech
    while a synthetic tone gave 1.00). Each run now anchors at its own start, exactly like
    the source marks.

    Unvoiced samples are copied bit-exactly and never resynthesised.
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    out = y.copy()
    voiced = f0_sp > floor
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        a, b = i, j
        src_marks = []
        pos = float(a)
        while pos < b - 1:
            src_marks.append(int(pos))
            pos += max(sr / max(f0_sp[int(pos)], floor), 2.0)
        if refine and len(src_marks) >= 2:
            src_marks = list(refine_marks(y, src_marks, sr, f0_sp))
        tgt_marks = []
        pos = float(a)
        while pos < b - 1:
            tgt_marks.append(int(pos))
            f = target_f0_sp[int(pos)]
            pos += max(sr / max(f if f > floor else f0_sp[int(pos)], floor), 2.0)
        if len(src_marks) >= 2 and len(tgt_marks) >= 2:
            pad = int(sr / floor) * 2 + 4
            m = (b - a) + 2 * pad
            acc = np.zeros(m)
            win = np.zeros(m)
            k = 0
            for om in tgt_marks:
                while (k + 1 < len(src_marks)
                       and abs(src_marks[k + 1] - om) < abs(src_marks[k] - om)):
                    k += 1
                sm = src_marks[k]
                f = target_f0_sp[om] if target_f0_sp[om] > floor else f0_sp[om]
                half = int(max(sr / max(f, floor), 2.0))
                ga, gb = sm - half, sm + half
                if gb <= a - pad or ga >= b + pad:
                    continue
                lo_g, hi_g = max(ga, 0), min(gb, n)
                if hi_g <= lo_g:
                    continue
                seg = y[lo_g:hi_g]
                w = np.hanning(len(seg) + 2)[1:-1]
                o0 = (om - (sm - lo_g)) - (a - pad)
                s0 = max(o0, 0)
                s1 = min(o0 + len(seg), m)
                if s1 <= s0:
                    continue
                acc[s0:s1] += seg[s0 - o0:s1 - o0] * w[s0 - o0:s1 - o0]
                win[s0:s1] += w[s0 - o0:s1 - o0]
            good = win > 1e-3
            seg_out = out[a:b]
            local = acc[pad:pad + (b - a)]
            lw = win[pad:pad + (b - a)]
            sel = lw > 1e-3
            seg_out[sel] = local[sel] / lw[sel]
            out[a:b] = seg_out
        i = j
    return out


def identity_error(y, sr, f0_frames, frame_period_s=0.005):
    """How transparent is the engine? Resynthesise at the SAME F0 and compare."""
    f0_sp = f0_per_sample(f0_frames, frame_period_s, len(y), sr)
    y2 = psola(y, sr, f0_sp, f0_sp)
    a = np.asarray(y, dtype=np.float64)
    ref = float(np.sqrt((a ** 2).mean()) + 1e-12)
    err = float(np.sqrt(((a - y2) ** 2).mean()))
    return {"snr_db": 20 * np.log10(ref / (err + 1e-12)),
            "corr": float(np.corrcoef(a, y2)[0, 1])}
