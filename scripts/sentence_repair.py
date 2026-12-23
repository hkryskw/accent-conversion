#!/usr/bin/env python3
"""Sentence-level pitch repair: impose the native template contour onto the learner's OWN
voice with WORLD. This closes the loop (diagnose -> repair -> re-measure).

Why this shape of solution
--------------------------
Earlier sessions established three things about pitch work that are baked in here:
  * generating the contour symbolically and imposing it beats "mapping a TTS contour" --
    the TTS itself does not realise the intended accent;
  * only shift, never rescale by std: z-score mapping halved a 2-3 semitone drop;
  * impose F0 only where the learner was voiced, so silences and voiceless consonants
    keep their natural zero F0.

Method
------
The template is a per-mora contour in semitones relative to a speaker's own mean. The
learner's own median F0 becomes the base, so the SHAPE comes from the natives and the
PITCH LEVEL stays theirs. Per-frame targets are linearly interpolated between mora centres
(not stepped at boundaries) to avoid discontinuities, then WORLD resynthesis replaces
only F0 -- spectral envelope is untouched, so timbre is preserved.

Verification is part of the tool, not an afterthought: after writing the repaired wav it
re-extracts the contour and reports r against the same template, so "it worked" is
measured rather than asserted.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
DB_NPZ = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
DB_JSON = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
# Tempo normalisation band. Below TEMPO_MIN the take is already close enough to native and
# stretching would only add artefacts; above TEMPO_MAX rubberband sounds hurried, so the
# ratio is capped and flagged.
TEMPO_MIN = 1.05
TEMPO_MAX = 1.60
# Adaptive tempo policy (user spec, 2026-12-14):
#   * close to native  -> correct only a little (keep the learner's character)
#   * far from native  -> correct aggressively, but NOT all the way to native
#   * beyond TEMPO_FAR -> clamp, so every very-slow take gets the same aggressive treatment
# The thresholds are placeholders until the user supplies real learner accents to calibrate.
TEMPO_NEAR = 1.15          # below this, only a gentle nudge
TEMPO_FAR = 1.50           # beyond this, clamp the deviation
TEMPO_S_NEAR = 0.35        # fraction of the gap closed when near native
TEMPO_S_FAR = 0.85         # fraction closed when far (never 1.0: we approach, not match)
TEMPO_STRENGTH = None      # None => use the adaptive policy above


def mora_centres(p, groups):
    """(centre_s, end_s) per mora, used to interpolate the contour."""
    return [(0.5 * (g[0][0] + g[-1][1]), g[-1][1]) for g in groups]


def build_target_f0(n_frames, frame_period_s, centres, tmpl_rel, base_hz):
    """Frame-level target F0 (Hz), interpolated between mora centres; 0 where no mora."""
    t = np.arange(n_frames) * frame_period_s
    c = np.array([c for c, _ in centres])
    hz = base_hz * (2.0 ** (tmpl_rel / 12.0))
    # linear interpolation across mora centres, held constant before the first / after last
    out = np.interp(t, c, hz)
    return out


def smooth_within_islands(field, voiced, frame_ms, window_ms=150.0):
    """Smooth the semitone offset field INSIDE each voiced island, never across gaps.

    Why per-island: the field is interpolated between mora centres and then smoothed with a
    global kernel. Where a voiceless consonant or a closure sits between two morae, that
    interpolation passes straight through the gap, so the two sides get different offsets and
    the vowel that follows can be pulled down then up again -- the "spoon" shape (先凹后凸)
    seen inside a single vowel during long-sentence repair. Restricting smoothing to each
    contiguous voiced island (Gaussian, ~150 ms) keeps one constant/slowly varying offset per
    vowel; islands shorter than the window get their own mean instead of a curve.
    """
    out = np.array(field, dtype=float).copy()
    n = len(out)
    runs = []
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        runs.append((i, j))
        i = j
    k = max(3, int(round(window_ms / max(frame_ms, 1e-6))))
    if k % 2 == 0:
        k += 1
    half = k // 2
    x = np.arange(k) - half
    sigma = max(1.0, k / 6.0)
    kern = np.exp(-0.5 * (x / sigma) ** 2)
    kern /= kern.sum()
    for a, b in runs:
        seg = out[a:b].copy()
        if not np.isfinite(seg).any():
            continue
        finite = np.isfinite(seg)
        if not finite.all():
            idx = np.arange(len(seg))
            seg = np.interp(idx, idx[finite], seg[finite])
        if (b - a) * frame_ms < window_ms or len(seg) < 3:
            seg[:] = float(np.mean(seg))
        else:
            ext = np.pad(seg, half, mode="edge")
            seg = np.convolve(ext, kern, mode="valid")[:len(seg)]
        out[a:b] = seg
    return out


def build_offset_field(n_frames, frame_period_s, centres, tmpl_rel, learner_mora_st,
                       max_st=6.0):
    """Smooth per-frame ST offset to ADD to the original F0 (preferred mode).

    Replacing F0 wholesale with one value per mora flattens the pitch movement *inside*
    each mora. That destroyed a real cue in practice: など was a rising 96 -> 159 Hz
    (a +8.7 st sweep), and replacing it with the template's per-mora values turned it into
    a -7.1 st fall. The spectral envelope stayed intact (RMS within 0.4 dB) yet the word
    stopped being recognisable to the listener.

    So instead compute the per-mora correction (target - original), smooth it heavily over
    time, and add it to whatever the learner actually did. The macro contour moves to the
    standard while within-mora micro-melody survives.
    """
    t = np.arange(n_frames) * frame_period_s
    c = np.array([c for c, _ in centres])
    corr = tmpl_rel - learner_mora_st          # semitone correction per mora
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = np.clip(corr, -max_st, max_st)
    field = np.interp(t, c, corr)
    # heavy smoothing so no syllable gets an abrupt pitch break
    k = max(3, int(round(0.12 / frame_period_s)) | 1)
    kernel = np.ones(k) / k
    field = np.convolve(field, kernel, mode="same")
    return field


def _smooth_mask(mask, gap_s, island_s, frame_period_s):
    """Fill short unvoiced gaps and drop short voiced islands.

    WORLD clicks at voicing boundaries. If the mask flips 0->1->0 within a few frames
    (common in quiet passages and around plosives), the synthesised signal gets impulses
    -- audible as 毛刺. Merging sub-30 ms gaps and discarding sub-30 ms islands removes
    those flips without touching real speech.
    """
    m = mask.astype(bool).copy()
    n = len(m)
    max_gap = max(1, int(round(gap_s / frame_period_s)))
    max_isl = max(1, int(round(island_s / frame_period_s)))
    i = 0
    while i < n:                      # fill short gaps
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < n:                      # drop short islands
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            if (j - i) <= max_isl:
                m[i:j] = False
            i = j
        else:
            i += 1
    return m


def tempo_policy(ratio, near=TEMPO_NEAR, far=TEMPO_FAR,
                 s_near=TEMPO_S_NEAR, s_far=TEMPO_S_FAR, cap=TEMPO_MAX):
    """Adaptive correction amount for a given current/native duration ratio.

    Returns (applied_rate, strength, clamped). `applied_rate` is how much to speed up
    (>1 = compress), chosen so the result APPROACHES native without reaching it.
    """
    if ratio <= TEMPO_MIN:
        return 1.0, 0.0, False
    clamped = ratio > far
    r = min(ratio, far)
    if r <= near:
        s = s_near
    else:
        t = (r - near) / max(far - near, 1e-6)
        s = s_near + t * (s_far - s_near)
    applied = 1.0 + s * (r - 1.0)
    return min(applied, cap), s, clamped


def _erode_mask(mask, frame_ms, ms):
    """Shrink voiced runs by `ms` at both ends.

    `mask` is indexed at the FRAME rate, so the erosion length must be converted with
    frame_ms, not the sample rate. Getting that wrong turned 25 ms into 1200 frames (6 s)
    and wiped the entire voiced mask, which made base_hz NaN and the correction nonsense.

    Without erosion, WORLD drags pitch from a neighbouring vowel into a devoiced mora:
    measured on the colleague take, mora 6 (the /k/ of こんにちは, unvoiced in the source) came
    back at 194 Hz, a sung consonant that alone dropped the correlation 0.576 -> 0.339 even
    though the correction field was only +-3 st.
    """
    n = int(round(ms / max(frame_ms, 1e-6)))
    if n <= 0 or not mask.any():
        return mask
    out = mask.copy()
    idx = np.where(mask)[0]
    # runs
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    for s, e in zip(starts, ends):
        if e - s > 2 * n:
            out[s:s + n] = False
            out[e - n + 1:e + 1] = False
        else:
            out[s:e + 1] = False
    return out


# Phones that actually carry Japanese pitch: vowels and the moraic nasal. Pitch accent is a
# property of these, so resynthesising only them keeps voiced consonants (n, m, r, ...) as
# original audio. Measured: resynthesising voiced consonants too raised spectral flatness --
# the graininess that reads as "much more noise" -- by 47%; restricting to vowels+N halves it.
PITCH_PHONES = {"a", "i", "u", "e", "o", "I", "U", "N"}

# Kept for reference: phones that can never carry pitch.
NEVER_VOICED = {
    "sil", "pau", "sp", "cl",
    "k", "ky", "t", "ty", "p", "py", "s", "sh", "ch", "ts", "h", "hy", "f",
    "q", "v",
}


_BIGVGAN = None


def _bigvgan_resynth(y, sr, n_fft=1024, hop=256, win=1024, n_mels=80):
    """Re-vocode a WORLD-synthesised waveform with BigVGAN v2 22.05 kHz (80-band mel).

    Two details matter:
      * the mel MUST come from BigVGAN's own frontend (librosa Slaney scale). Measured on a
        JVS reference: torchaudio's default HTK mel scale pushed the output F0 from 143.9 to
        191.3 Hz (+3.5 st), while the librosa frontend reproduces 142.5 Hz;
      * the input is RMS-normalised to -25 dBFS, the level the vocoder's training material
        was normalised to.
    """
    global _BIGVGAN
    import librosa
    import torch
    target_sr = 22050
    y22 = y if sr == target_sr else librosa.resample(
        np.asarray(y, dtype="float64"), orig_sr=sr, target_sr=target_sr)
    y22 = np.asarray(y22, dtype="float64")
    rms = float(np.sqrt((y22 ** 2).mean()) + 1e-12)
    y22 = y22 * (10 ** (-25.0 / 20.0) / rms)
    pk = float(np.abs(y22).max())
    if pk > 0.98:
        y22 *= 0.98 / pk
    if _BIGVGAN is None:
        seedv = os.environ.get("SEEDVC_ROOT", "/mnt/d/自研模型/seed-vc")
        if seedv not in sys.path:
            sys.path.insert(0, seedv)
        from modules.bigvgan import bigvgan
        voc = bigvgan.BigVGAN.from_pretrained(
            "nvidia/bigvgan_v2_22khz_80band_256x", use_cuda_kernel=False)
        voc.remove_weight_norm()
        voc = voc.eval()
        if torch.cuda.is_available():
            voc = voc.cuda()
        _BIGVGAN = voc
    from modules.bigvgan import meldataset
    mel = meldataset.mel_spectrogram(
        torch.from_numpy(y22.astype("float32")).unsqueeze(0),
        n_fft=n_fft, num_mels=n_mels, sampling_rate=target_sr,
        hop_size=hop, win_size=win, fmin=0, fmax=None, center=False)
    dev = next(_BIGVGAN.parameters()).device
    with torch.no_grad():
        wav = _BIGVGAN(mel.to(dev)).squeeze().float().cpu().numpy()
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=target_sr, target_sr=sr)
    return np.asarray(wav, dtype="float64")


def _phase_align_islands(y_orig, y_syn, mask, sr, fade_ms=12.0, max_ms=8.0):
    """Align each resynthesised island's phase to the original before the crossfade.

    The synthesized signal has an arbitrary phase relative to the source. A linear 12 ms
    crossfade between two anti-phase signals cancels (measured at 11.895 s: components
    -32.1 / -31.9 dBFS, mixed -38.3 dBFS). For each island we search a small lag (+-max_ms)
    that maximises the correlation of the two signals in the fade zones, then apply that
    lag to the island. Verified: corr -0.612 -> +0.485, mixed level back to -32.4 dBFS.
    """
    out = np.array(y_syn, dtype=float).copy()
    n = min(len(out), len(y_orig))
    fade = max(1, int(sr * fade_ms / 1000.0))
    max_lag = max(1, int(sr * max_ms / 1000.0))
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        L = j - i
        if L > 4 * fade:
            zones = [(i, min(j, i + fade)), (max(i, j - fade), j)]
            lim = min(max_lag, L - 1)
            best_lag, best_c = 0, -2.0
            for lag in range(-lim, lim + 1):
                num = den1 = den2 = 0.0
                for (a, b) in zones:
                    aa, bb = a + lag, b + lag
                    if aa < 0 or bb > n:
                        continue
                    o = y_orig[a:b]
                    s = y_syn[aa:bb]
                    num += float(np.dot(o, s))
                    den1 += float(np.dot(o, o))
                    den2 += float(np.dot(s, s))
                if den1 > 0 and den2 > 0:
                    c = num / (np.sqrt(den1 * den2) + 1e-12)
                    if c > best_c:
                        best_c, best_lag = c, lag
            if best_lag != 0 and best_c > 0.0 and 0 <= i + best_lag and j + best_lag <= n:
                out[i:j] = y_syn[i + best_lag:j + best_lag]
        i = j
    return out


def _mask_runs(mask):
    """(start, end) sample/frame index pairs of contiguous True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


# phones that carry no periodic pitch: unvoiced consonants and pauses. Splicing inside one
# of these has no phase to cancel, so no cross-correlation is needed there.
_UNVOICED_SPLICE = {"p", "t", "k", "f", "s", "sh", "h", "hy", "ch", "ts", "ky", "py", "cl",
                    "sil", "pau", "sp"}
_BUFFER_S = 0.100


def _preferred_splice(spans, edge_s, direction, limit_s=_BUFFER_S):
    """Centre of the nearest unvoiced consonant / pause within `limit_s` of an edge.

    direction=-1 looks left of edge_s, +1 looks right. Returns None when nothing suitable
    is in range.
    """
    best = None
    for s in spans:
        a, b = s.get("start"), s.get("end")
        if a is None or b is None or s["phone"] not in _UNVOICED_SPLICE:
            continue
        if direction < 0:
            if b > edge_s + 1e-9 or b < edge_s - limit_s - 1e-9:
                continue
        else:
            if a < edge_s - 1e-9 or a > edge_s + limit_s + 1e-9:
                continue
        c = 0.5 * (a + b)
        d = abs(c - edge_s)
        if best is None or d < best[0]:
            best = (d, c)
    return None if best is None else best[1]


def _slope_limit(x, mask, dt, max_rate=60.0):
    """Clamp frame-to-frame change to max_rate semitones/second inside each True run."""
    out = np.array(x, dtype=float).copy()
    step = float(max_rate) * float(dt)
    for (a, b) in _mask_runs(mask):
        if b - a < 2:
            continue
        for k in range(a + 1, b):
            d = out[k] - out[k - 1]
            if d > step:
                out[k] = out[k - 1] + step
            elif d < -step:
                out[k] = out[k - 1] - step
        for k in range(b - 2, a - 1, -1):
            d = out[k] - out[k + 1]
            if d > step:
                out[k] = out[k + 1] + step
            elif d < -step:
                out[k] = out[k + 1] - step
    return out


def _match_levels(y_orig, y_syn, mask, sr, min_ms=40.0, pad_ms=12.0):
    """Scale each resynthesised island so its RMS matches the original there.

    WORLD does not preserve level under a pitch change: on the long take the vowel at
    3.65-3.85 s came back 3 dB quieter than the original while the surrounding room tone was
    untouched, so the signal-to-noise ratio dropped and the noise became audibly more
    prominent. Matching each voiced island's RMS restores SNR without touching the noise.

    The gain is applied with a pad equal to the blend fade: the final mix uses weight w that
    is non-zero for ~12 ms OUTSIDE the mask, and a neural vocoder (6.5x louder than its
    input) left those fade samples unscaled -> a 0.15 spike at every vowel edge.
    """
    out = np.array(y_syn, dtype=float).copy()
    min_len = int(sr * min_ms / 1000.0)
    pad = int(sr * pad_ms / 1000.0)
    n = min(len(out), len(y_orig))
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if j - i >= min_len:
            e1 = float(np.sqrt((y_orig[i:j] ** 2).mean()) + 1e-12)
            e2 = float(np.sqrt((out[i:j] ** 2).mean()) + 1e-12)
            if e2 > 1e-9:
                g = e1 / e2
                # a huge factor means the segment is essentially wrong; clamp anyway.
                # The lower bound must accommodate a neural vocoder: BigVGAN outputs 6.5x
                # the RMS of its input, so the required gain is ~0.15 (was clipped at 0.25,
                # leaving the whole take 3.7 dB too loud).
                g = float(np.clip(g, 0.05, 4.0))
                out[max(0, i - pad):min(n, j + pad)] *= g
        i = j
    return out


def _smooth_weight(mask, sr, fade_ms=12.0):
    """Per-sample 0..1 weight with raised-cosine transitions around `mask`.

    Used to blend the resynthesised signal into the original: inside voiced spans we take
    the corrected audio, outside we take the source, and the joins are ramped so there is no
    click. Hard splicing produced audible steps at every word edge.
    """
    w = np.asarray(mask, dtype=float)
    f = max(1, int(round(sr * fade_ms / 1000.0)))
    if f > 1:
        ker = np.hanning(2 * f + 1)
        ker /= ker.sum()
        w = np.convolve(w, ker, mode="same")
    return np.clip(w, 0.0, 1.0)


def _span_mask(spans, n_samples, sr, pad_ms=8.0, y=None, quiet_db=-20.0):
    """Per-sample mask of spans whose phone carries pitch (vowels and the moraic nasal).

    Also rejects spans that are essentially silent. The CTC aligner sometimes puts a mora
    over a pause: on the 26 s take the きょ/お of 今日は landed on 3.614-3.859 s where the
    level is -66.5 and -69.6 dBFS against a median span level of -41.9, i.e. a real pause
    (verified in Praat: no F0 peaks at all). Resynthesising those spans turned silence into
    a synthesized vowel -- heard as extra noise in the pause.
    """
    m = np.zeros(n_samples, dtype=bool)
    pad = int(round(sr * pad_ms / 1000.0))
    if y is None:
        spans = [s for s in spans if s["phone"] in PITCH_PHONES]
    else:
        levels = []
        for s in spans:
            if s.get("start") is None or s.get("end") is None:
                levels.append(-120.0)
                continue
            a, b = int(s["start"] * sr), int(s["end"] * sr)
            seg = y[max(a, 0):min(b, len(y))]
            levels.append(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12)
                          if len(seg) else -120.0)
        med = float(np.median([v for v in levels if v > -120.0])) if levels else -120.0
        keep = []
        for s, lv in zip(spans, levels):
            if s["phone"] not in PITCH_PHONES:
                continue
            if lv < med + quiet_db:
                continue
            keep.append(s)
        spans = keep
    for s in spans:
        if s.get("start") is None or s.get("end") is None:
            continue
        if s["phone"] not in PITCH_PHONES:
            continue
        a = max(0, int(s["start"] * sr) - pad)
        b = min(n_samples, int(s["end"] * sr) + pad)
        if b > a:
            m[a:b] = True
    return m


def repair(wav, utt=None, out_path=None, frame_period=5.0, mode="offset", max_st=6.0,
           engine="psola", tempo_native=False, tempo_strength=None,
           tempo_first=False, text=None, dump_dir=None, text_parts=None,
           strength=1.0, max_shift_st=8.0, target_override=None,
           curve="linear", tau_st=1.0, deadzone_st=0.0):
    """Impose a standard contour on `wav`. Returns a dict of measurements.

    The standard comes from the native median template when `utt` is one of the 100 JVS
    parallel sentences, and from the BiGRU sequence predictor otherwise (`text` required).
    Same three-tier policy as sentence_standard.resolve_reference: an isolated short word is
    NOT handled here (its accent is a dictionary question, and the sequence model gets
    atamadaka wrong on 2-mora words).

    `text_parts` switches to paragraph mode: the caller passes one text per sentence and the
    whole audio is repaired in a single pass against the concatenated predictions.
    """
    tmpl_db = np.load(DB_NPZ, allow_pickle=True)
    source = None
    if text_parts:
        # Paragraph mode. Previously a long take was split at the pauses, each part repaired
        # and the pieces spliced back. That is where timing can drift and word order can get
        # scrambled: every splice is a decision about where a word belongs. Instead keep the
        # audio in ONE piece -- align the whole transcript, build the target by concatenating
        # the per-sentence predicted contours, and run WORLD once over the whole file. The
        # output then has exactly the input's frame count and every word stays in place.
        from seq_contour_predictor import predict_sentence_contour
        from sentence_standard import SEQ_THRESHOLD, is_short_word
        if any(is_short_word(t) for t in text_parts):
            raise SystemExit("短孤立词请用词级重音判定（accent_report.py）")
        tmpl_rel = np.concatenate([predict_sentence_contour(t) for t in text_parts])
        text = text or "".join(text_parts)
        source = (f"BiGRU 序列预测 ×{len(text_parts)}"
                  f" (阈值 {SEQ_THRESHOLD:.3f})，{len(tmpl_rel)} 拍，单次合成不切分")
        if target_override is not None:
            ov = np.asarray(target_override, dtype=float)
            if len(ov) != len(tmpl_rel):
                raise SystemExit(f"target_override 长度 {len(ov)} != 预测拍数 {len(tmpl_rel)}")
            tmpl_rel = ov
            source = (f"风格匹配目标轮廓（{len(tmpl_rel)} 拍，"
                      f"由 BiGRU 轮廓按匹配声优幅度缩放），单次合成不切分")
    elif utt and utt in tmpl_db.files:
        tmpl_rel = tmpl_db[utt]
        text = text or jp.transcripts()[utt]
        source = f"母语中位模板（{utt}）"
    elif text:
        from seq_contour_predictor import predict_sentence_contour
        from sentence_standard import SEQ_THRESHOLD, is_short_word
        if is_short_word(text):
            raise SystemExit("短孤立词请用词级重音判定（accent_report.py），"
                             "句级序列模型对 2 拍头高词的判向不可靠")
        tmpl_rel = predict_sentence_contour(text)
        source = f"BiGRU 序列预测 (阈值 {SEQ_THRESHOLD:.3f})"
    else:
        raise SystemExit("需要 --utt（100 句之一）或 --text（任意句）")
    print(f"  标准来源：{source}  ({len(tmpl_rel)} 拍)")

    # Optionally stretch BEFORE the pitch repair. Stretching a signal that has already been
    # resynthesised compounds whatever smearing the synthesis left; stretching the original
    # first gives the repair a clean, already-normalised input. Which order is cleaner is
    # exactly what the listener's "sounds like two people" complaint asks us to find out.
    pre_tempo = None
    if tempo_native and tempo_first:
        import json as _json
        from tempo_align import stretch_rate as _stretch
        db = _json.load(open(os.path.join(AC, "dataset", "jvs_sentence_duration.json"),
                             encoding="utf-8"))
        base = (db.get(utt) or {}).get("median_s") if utt else None
        if base is None and text:
            # arbitrary sentence: no measured native duration, so ask the prosody model
            # (utterance-total MAPE 3.68%) instead of silently skipping tempo work
            try:
                from process_inbox import predicted_total_sec
                base = predicted_total_sec(text)
            except Exception:
                base = None
        cur = float(sf.info(wav).duration)
        if base and cur / float(base) >= TEMPO_MIN:
            ratio = cur / float(base)
            if tempo_strength is None:
                applied, strength, clamped = tempo_policy(ratio)
            else:
                strength = float(tempo_strength)
                applied = min(1.0 + strength * (ratio - 1.0), TEMPO_MAX)
                clamped = ratio > TEMPO_FAR
            tmpw = wav + ".pre.wav"
            _stretch(wav, tmpw, applied)
            pre_tempo = {"native_s": round(float(base), 3), "before_s": round(cur, 3),
                         "ratio_before": round(ratio, 3),
                         "strength": round(float(strength), 3),
                         "applied": round(applied, 3), "order": "tempo_first",
                         "clamped_at_far": bool(clamped)}
            wav = tmpw
            tempo_native = False        # already applied


    # --- alignment + learner contour (16 kHz normalised, same as the checker) ----------
    prep = jp.prepare_learner_audio(wav)
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        shutil.copyfile(prep, os.path.join(dump_dir, "01_normalized_16k_mono.wav"))
    spans, score = align(prep, text, CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    if len(groups) != len(tmpl_rel):
        raise SystemExit(f"拍数不一致：对齐 {len(groups)} / 模板 {len(tmpl_rel)}，无法修复")
    prep_y, _ = sf.read(prep, dtype="float32")
    learner = jp.mora_f0_st(prep, groups)
    ok = np.isfinite(learner)
    if ok.sum() < 5:
        raise SystemExit("有声音的拍太少，无法确定音高基准")
    r_before = float(np.corrcoef(learner[ok] - np.nanmean(learner[ok]),
                                 tmpl_rel[ok])[0, 1])
    if dump_dir:
        with open(os.path.join(dump_dir, "02_mora_table.csv"), "w",
                  encoding="utf-8") as fh:
            fh.write("mora,start_s,end_s,learner_st,template_st,correction_st\n")
            for i, g in enumerate(groups):
                if i >= len(tmpl_rel):
                    break
                s0, s1 = g[0][0], g[-1][1]
                lv = learner[i] if i < len(learner) else float("nan")
                tv = tmpl_rel[i]
                corr = (tv - np.nanmedian(tmpl_rel)) - (lv - np.nanmedian(learner))
                fh.write(f"{i+1},{s0:.3f},{s1:.3f},"
                         f"{'' if not np.isfinite(lv) else round(float(lv),3)},"
                         f"{'' if not np.isfinite(tv) else round(float(tv),3)},"
                         f"{'' if not np.isfinite(corr) else round(float(corr),3)}\n")

    # --- resynthesise at the ORIGINAL sample rate for better quality -------------------
    y, sr = sf.read(wav, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=frame_period)

    voiced = f0 > 0
    # Voicing is not enough to decide where pitch may be imposed: harvest occasionally
    # reports F0 inside a pause, and synthesising there produced a 68 Hz tone in what
    # should be a 560 ms silence (measured). Gate on frame ENERGY as well, so near-silent
    # regions are forced to 0 regardless of what the tracker claimed.
    hop = max(1, int(round(sr * frame_period / 1000.0)))
    nf = len(f0)
    yy = np.pad(y, (0, max(0, nf * hop - len(y))))
    fr_rms = np.sqrt((yy[:nf * hop].reshape(nf, hop) ** 2).mean(axis=1))
    quiet = fr_rms < max(1e-4, 0.02 * float(np.percentile(fr_rms, 95)))
    voiced &= ~quiet
    voiced = _smooth_mask(voiced, 0.03, 0.03, frame_period / 1000.0)
    # Pull the voiced edges in so pitch is never imposed on a devoiced consonant.
    voiced = _erode_mask(voiced, frame_period, 25.0)
    # Restrict to phones that can actually be voiced (alignment-driven). Without this the
    # geminate closure of インターネット received a 192 Hz tone and the sokuon vanished.
    may = _span_mask(spans, len(y), sr, y=y)
    # Do not resynthesise near-silent voiced material. The 3.65-3.85 s window of the 26 s take
    # is the きょ/お of 今日は and sits 27 dB below the utterance, at -68 dBFS: there is
    # nothing audible to correct, but WORLD's texture (spectral flatness +56%) is exposed
    # exactly because the level is so low. Leave anything more than 25 dB under the median
    # frame level untouched.
    quiet_samples = np.zeros(len(may), dtype=bool)
    try:
        _hop_g = max(1, int(round(sr * 0.01)))
        _n_g = len(y) // _hop_g
        if _n_g > 0:
            _fr = np.sqrt((y[:_n_g * _hop_g].reshape(_n_g, _hop_g) ** 2).mean(axis=1))
            _db = 20 * np.log10(_fr + 1e-12)
            _floor = float(np.median(_db)) - 25.0
            _quiet_fr = _db < _floor
            _quiet_sp = np.repeat(_quiet_fr, _hop_g)
            if len(_quiet_sp) < len(may):
                _quiet_sp = np.concatenate([_quiet_sp,
                                             np.zeros(len(may) - len(_quiet_sp), bool)])
            _before_n = int(may.sum())
            may &= ~_quiet_sp[:len(may)]
            quiet_samples = _quiet_sp[:len(may)].copy()
            print(f"  [guard] 近无害段不重合成：{(_before_n - int(may.sum()))/sr*1000:.0f} ms "
                  f"（< 中位 -25 dB = {_floor:.1f} dBFS）")
    except Exception:
        pass
    hop0 = max(1, int(round(sr * frame_period / 1000.0)))
    nf0 = len(voiced)
    idx0 = (np.arange(nf0) * hop0).astype(int)
    idx0 = np.clip(idx0, 0, max(len(y) - 1, 0))
    voiced &= may[idx0]

    # Single-frame F0 spikes. Measured on 003_take1: harvest reports a 350 Hz frame in the
    # middle of a 115 Hz sentence (a tracker octave/lock error). WORLD faithfully re-synthesises
    # that spike, so the "correction" would ship a click. Drop frames that jump more than
    # SPIKE_ST semitones from the local median and are isolated (<= SPIKE_MAX_FRAMES long).
    SPIKE_ST, SPIKE_MAX_FRAMES = 7.0, 3
    f0c = f0.copy()
    if voiced.any():
        idx = np.where(voiced)[0]
        half = max(2, int(round(0.04 / (frame_period / 1000.0))))
        for i in idx:
            a, b = max(0, i - half), min(len(f0), i + half + 1)
            local = f0c[a:b][voiced[a:b]]
            local = local[np.isfinite(local) & (local > 0)]
            if local.size < 3:
                continue
            med = float(np.median(local))
            if med > 0 and abs(12.0 * np.log2(max(f0c[i], 1e-6) / med)) > SPIKE_ST:
                f0c[i] = 0.0
                voiced[i] = False
    f0 = f0c          # the loop edited a copy; without writing it back the filter was a no-op
    # Octave-error guard, global. The local spike filter above only catches short isolated
    # jumps (<=3 frames, >7 st from the local median). A longer tracking error survives it:
    # on the 26 s take, mora 98 sat at +19 st (438 Hz against a 145 Hz median -- exactly 3x,
    # i.e. the tracker locked onto a harmonic) and was never corrected. That ONE point has
    # enough variance to drag r from ~0.95 down to 0.52.
    # Anything more than an octave from the utterance's own median is not this speaker.
    if voiced.any():
        med_all = float(np.median(f0[voiced]))
        if med_all > 0:
            dev = np.abs(12.0 * np.log2(np.maximum(f0, 1e-6) / med_all))
            bad = voiced & (dev > 12.0)
            n_bad = int(bad.sum())
            if n_bad:
                f0[bad] = 0.0
                voiced[bad] = False
                print(f"  [guard] 剔除 {n_bad} 帧离本人中位 >12 st 的追踪错误"
                      f"（最远 {dev[bad].max():.1f} st）")
    base_hz = float(np.median(f0[voiced]))
    centres = mora_centres(prep, groups)
    # re-centre the template on its median so the learner's pitch level is kept
    tmpl_shape = tmpl_rel - np.nanmedian(tmpl_rel)

    # --- outer buffer: 100 ms cosine ramp, splice point pulled to unvoiced/pause centres ---
    # Per may island, expand +-100 ms; if an unvoiced consonant or pause lies in that window
    # put the splice at its centre (no phase to cancel there). In the expanded region the
    # applied offset ramps cos-style from 0 at the splice to the target at the surgery edge.
    _regions = []
    for (a, b) in _mask_runs(may):
        la = _preferred_splice(spans, a / sr, -1)
        rb = _preferred_splice(spans, b / sr, +1)
        _regions.append((a / sr - _BUFFER_S if la is None else la,
                         b / sr + _BUFFER_S if rb is None else rb))
    _regions.sort()
    _merged = []
    for (a, b) in _regions:
        if _merged and a <= _merged[-1][1] + 1e-6:
            _merged[-1] = (_merged[-1][0], max(_merged[-1][1], b))
        else:
            _merged.append((a, b))
    hop_fr = max(1, int(round(sr * frame_period / 1000.0)))
    splice_frames = np.zeros(len(voiced), dtype=bool)
    ramp_frames = np.zeros(len(voiced), dtype=float)
    for (a, b) in _merged:
        i0 = max(0, int(round(a * sr / hop_fr)))
        i1 = min(len(voiced), int(round(b * sr / hop_fr)) + 1)
        if i1 <= i0:
            continue
        splice_frames[i0:i1] = True
        core = np.where(voiced[i0:i1])[0]
        if core.size == 0:
            continue
        fc, lc = i0 + int(core[0]), i0 + int(core[-1])
        if fc > i0:
            u = np.arange(1, fc - i0 + 1) / (fc - i0 + 1)
            ramp_frames[i0:fc] = 0.5 * (1.0 - np.cos(np.pi * u))
        ramp_frames[fc:lc + 1] = 1.0
        if lc < i1 - 1:
            v = np.arange(1, i1 - lc) / (i1 - lc)
            ramp_frames[lc + 1:i1] = 0.5 * (1.0 + np.cos(np.pi * v))
    splice_mask = np.zeros(len(y), dtype=bool)
    for (a, b) in _merged:
        aa, bb = max(0, int(a * sr)), min(len(y), int(b * sr))
        if bb > aa:
            splice_mask[aa:bb] = True
    # the near-silence guard must also protect the buffer: resynthesising silence was what
    # made the 3.65-3.85 s pause audibly noisy before (flatness +56%). Keep the source there.
    splice_mask &= ~quiet_samples[:len(splice_mask)]
    # frames whose F0 may be replaced: voiced + inside the splice region (buffer included)
    apply_mask = splice_frames & (f0 > 0) & ~quiet

    if mode == "offset":
        # preserve within-mora melody: add a smoothed correction to the original F0
        learner_mora = np.full(len(tmpl_rel), np.nan)
        for i, g in enumerate(groups):
            if i < len(learner):
                learner_mora[i] = learner[i]
        learn_rel = learner_mora - np.nanmedian(learner_mora)
        field = build_offset_field(len(f0), frame_period / 1000.0, centres,
                                   tmpl_shape, learn_rel, max_st=max_st)
        # (1) smooth inside each voiced island only (never across unvoiced gaps), so a single
        #     vowel cannot get a "dip then bump" spoon shape.
        if voiced.any():
            field = smooth_within_islands(field, voiced, frame_period, 150.0)
            # Level preservation. The smoothing and the cap leave the field with a non-zero
            # median, which raises or lowers the whole take: measured on 003_take1 it pushed
            # the median 115.3 -> 122.5 Hz (+1.0 st). Removing the median over VOICED frames
            # fixes that and cannot change the Pearson r (shift-invariant).
            field = field - float(np.median(field[voiced]))
        # (2) strength and hard cap: applied = strength * clip(delta, -cap, +cap).
        #     Default strength 0.6 and cap 2.5 st deliberately trade some correction for
        #     naturalness: the full-strength correction was pulling onsets down hard enough
        #     to sound unnatural on long sentences.
        # optional response curve:
        #   deadzone: |field| < deadzone_st gets no correction (already-close morae untouched)
        #   log     : sign(f) * tau * ln(1 + |f|/tau), compresses large excursions so the
        #             same strength means less extreme movement (tau ~1 st)
        _f = field
        if deadzone_st > 0:
            _f = np.sign(_f) * np.maximum(np.abs(_f) - deadzone_st, 0.0)
        if curve == "log":
            _f = np.sign(_f) * tau_st * np.log1p(np.abs(_f) / tau_st)
        applied = float(strength) * np.clip(_f, -max_shift_st, max_shift_st)
        # outer cosine buffer + in-island slope limit
        applied = applied * ramp_frames
        if apply_mask.any():
            applied = _slope_limit(applied, apply_mask, frame_period / 1000.0, 60.0)
        if voiced.any():
            print(f"  [offset] strength {strength:.2f}  cap ±{max_shift_st:.1f} st  "
                  f"field {field[voiced].min():+.2f}..{field[voiced].max():+.2f} st  "
                  f"-> applied {applied[voiced].min():+.2f}..{applied[voiced].max():+.2f} st  "
                  f"buffer {_BUFFER_S*1000:.0f} ms")
        elif field.size:
            print(f"  [offset] strength {strength:.2f}  cap ±{max_shift_st:.1f} st  "
                  f"(no voiced frames)")
        want_hz = f0 * (2.0 ** (applied / 12.0))
    else:
        # replace (legacy): one value per mora, interpolated between centres
        want_hz = build_target_f0(len(f0), frame_period / 1000.0, centres, tmpl_shape,
                                  base_hz)
    # Frames we choose NOT to correct must keep their ORIGINAL pitch, not be zeroed.
    # `tgt = np.where(voiced, want_hz, 0)` meant "unvoiced" to WORLD, so every frame excluded
    # by the mask (eroded edges, consonants, closured) was re-rendered as NOISE even though
    # the source was voiced there. Measured on the colleague take1: the correction only
    # realised about half its intended size, and the de-voiced frames are exactly the
    # grainy texture that was reported as "much more noise".
    # Only frames where harvest itself found no pitch stay silent.
    keep_orig = (f0 > 0) & ~apply_mask
    tgt = np.where(apply_mask, want_hz, np.where(keep_orig, f0, 0.0))

    # Exact pitch-level preservation. Median-zeroing the field is not enough because the
    # median of a product is not the product of medians: on the colleague take the output
    # median came out 0.78 st high (138.5 -> 144.7 Hz). Rescaling in semitone space is a
    # constant offset, so the contour (and therefore r) is untouched while the speaker's
    # own pitch level is kept exactly.
    if apply_mask.any() and mode == "offset":
        cur = float(np.median(tgt[apply_mask]))
        want = float(np.median(f0[apply_mask]))
        if cur > 0 and want > 0:
            # keep the same "uncorrected frames keep their original pitch" rule here too:
            # this line used to re-zero them, silently undoing the fix above.
            tgt = np.where(apply_mask, tgt * (want / cur), np.where(keep_orig, f0, 0.0))

    if dump_dir:
        # frame-level analysis, so every number the repair uses can be inspected
        np.savez(os.path.join(dump_dir, "03_f0_analysis.npz"),
                 f0_hz=f0, t_sec=t, voiced=voiced,
                 target_hz=want_hz if mode == "offset" else tgt,
                 offset_field_st=(applied if mode == "offset"
                                  else np.zeros(len(f0))),
                 field_raw_st=(field if mode == "offset" else np.zeros(len(f0))),
                 strength=strength, max_shift_st=max_shift_st,
                 frame_period_ms=frame_period, sr=sr, base_hz=base_hz,
                 max_st=max_st)
        with open(os.path.join(dump_dir, "04_correction_field.csv"), "w",
                  encoding="utf-8") as fh:
            fh.write("time_s,f0_original_hz,correction_st,f0_target_hz,voiced\n")
            fld = applied if mode == "offset" else np.zeros(len(f0))
            for i in range(len(f0)):
                fh.write(f"{t[i]:.3f},{f0[i]:.3f},{fld[i]:+.4f},"
                         f"{tgt[i]:.3f},{int(voiced[i])}\n")

    if engine == "psola":
        # TD-PSOLA: move original grains to the new pitch-mark grid. Measured identity
        # transparency on this very take: corr 1.00000 / SNR 193.7 dB, versus WORLD's
        # 0.26 / -2.3 dB -- i.e. WORLD was itself the source of the roughness the user
        # heard, while PSOLA leaves untouched regions bit-exact and never re-estimates a
        # spectral envelope.
        from psola import f0_per_sample, psola as _psola
        f0_sp = f0_per_sample(f0, frame_period / 1000.0, len(y), sr)
        tgt_sp = f0_per_sample(want_hz, frame_period / 1000.0, len(y), sr)
        tgt_sp = np.where(f0_sp > 0, tgt_sp, 0.0)
        y2 = _psola(y, sr, f0_sp, tgt_sp)
    else:
        sp = pw.cheaptrick(y, f0, t, sr)
        ap = pw.d4c(y, f0, t, sr)
        y2 = pw.synthesize(tgt, sp, ap, sr, frame_period=frame_period)
        if engine == "bigvgan":
            # WORLD synthesises the target F0/envelope, then a mel-domain neural vocoder
            # (BigVGAN v2 22.05 kHz) re-synthesises the waveform. WORLD's frame-wise phase
            # and per-frame amplitude are what makes the waveform stutter at vowel edges
            # (the picture the user sent); a mel vocoder produces one continuous signal.
            y2 = _bigvgan_resynth(y2, sr)
            if len(y2) < len(y):
                y2 = np.pad(y2, (0, len(y) - len(y2)))
            y2 = y2[:len(y)]

    # --- partial resynthesis: keep the ORIGINAL audio everywhere pitch is not imposed -----
    # Two measured complaints on the colleague's take are both caused by resynthesising
    # regions that should not be touched:
    #   * the geminate ッ (phone `cl`) came back voiced, so the sokuon disappeared
    #   * unvoiced stretches were re-rendered by WORLD, changing the noise from smooth to a
    #     grainy synthetic texture that reads as "much more noise" even though the measured
    #     level dropped 5 dB
    # Splicing the source back outside the voiced spans keeps consonants, closures and room
    # tone bit-exact, and pitch is still corrected wherever there is actually a voice.
    blend_mask = splice_mask if splice_mask.any() else may
    if mode == "offset" and blend_mask.any():
        # level-match the resynthesised islands BEFORE blending back with the original:
        # otherwise a vowel that came back 3 dB quieter leaves the untouched room tone
        # relatively louder (measured at 3.65-3.85 s of the long take).
        y2 = _match_levels(y, y2, blend_mask, sr)
        # phase-align each island before the crossfade. The vocoder/PSOLA re-synthesis has an
        # arbitrary phase relative to the original; at 11.895 s the BigVGAN component was
        # anti-correlated with the source (corr -0.61) and the 12 ms linear mix collapsed
        # from -32.1 / -31.9 dBFS to -38.3 dBFS -> the "stutter" at the end of がわ's /a/.
        # Aligning the island by a small lag (+-8 ms) restores the mix level to -32.4 dBFS.
        y2 = _phase_align_islands(y, y2, blend_mask, sr)
        w = _smooth_weight(blend_mask, sr, 12.0)
        n = min(len(y2), len(y))
        # equal-power (sin/cos) crossfade: when the two sides are not phase-coherent a
        # linear mix loses power (0.5+0.5 gives only ~-3 dB, anti-phase gives a hole).
        th = w[:n] * (np.pi / 2.0)
        y2 = y2[:n] * np.sin(th) + y[:n] * np.cos(th)

    # --- peak guard: WORLD phase re-synthesis can overshoot 1.0 and clip ------------------
    # New F0 peaks can line up in phase across harmonics after re-synthesis. If the output
    # peak exceeds 0.95, scale the whole take down proportionally; a single clipped peak is
    # audible crackle, and this is a uniform gain change, not a limiter.
    peak = float(np.max(np.abs(y2))) if len(y2) else 0.0
    if peak > 0.95:
        y2 = y2 * (0.95 / peak)
        print(f"  [peak] {peak:.4f} > 0.95 -> rescaled to 0.95 (factor {0.95/peak:.4f})")
    else:
        print(f"  [peak] {peak:.4f} <= 0.95, no clipping guard needed")

    # sanity: pitch level should be preserved (shape applied, not re-pitched)
    med_before = base_hz
    med_after = float(np.median(tgt[voiced])) if voiced.any() else float("nan")

    sf.write(out_path, y2.astype("float32"), sr)
    if dump_dir:
        # the pitch-repaired audio BEFORE any tempo change -- the key intermediate
        shutil.copyfile(out_path, os.path.join(dump_dir, "05_after_world_pitch.wav"))

    # --- optional: bring the take closer to native speaking rate ----------------------
    # This is an OUTPUT preference, deliberately separate from scoring: slow reading stays
    # legitimate for judgement (FINDINGS 10.2 removed the low-confidence penalty), but the
    # repaired audio is more useful if it also sounds like a native tempo.
    tempo = None
    if tempo_native:
        try:
            import json as _json
            from tempo_align import stretch_rate as _stretch
            db = _json.load(open(os.path.join(AC, "dataset", "jvs_sentence_duration.json"),
                                 encoding="utf-8"))
            base = (db.get(utt) or {}).get("median_s") if utt else None
            if base is None and text:
                # arbitrary sentence: no measured native duration, so ask the prosody model
                # (utterance-total MAPE 3.68%) rather than silently skipping the tempo step.
                try:
                    from process_inbox import predicted_total_sec
                    base = predicted_total_sec(text)
                except Exception:
                    base = None
                if base:
                    print(f"  [tempo-native] 无实测母语时长，用韵律模型估计 "
                          f"{base:.2f}s")
            cur = float(sf.info(out_path).duration)
            if base and cur > 0.2:
                ratio = cur / float(base)           # >1 means we are slower than native
                if ratio >= TEMPO_MIN:
                    if tempo_strength is None:
                        applied, strength, clamped = tempo_policy(ratio)
                    else:
                        strength = float(tempo_strength)
                        applied = min(1.0 + strength * (ratio - 1.0), TEMPO_MAX)
                        clamped = ratio > TEMPO_FAR
                    _stretch(out_path, out_path + ".t.wav", applied)
                    os.replace(out_path + ".t.wav", out_path)
                    tempo = {"native_s": round(float(base), 3),
                             "before_s": round(cur, 3),
                             "ratio_before": round(ratio, 3),
                             "strength": round(float(strength), 3),
                             "applied": round(applied, 3),
                             "after_s": round(float(sf.info(out_path).duration), 3),
                             "clamped_at_far": bool(clamped)}
                else:
                    tempo = {"native_s": round(float(base), 3),
                             "before_s": round(cur, 3),
                             "ratio_before": round(ratio, 3),
                             "strength": 0.0,
                             "applied": 1.0,
                             "after_s": round(cur, 3),
                             "clamped_at_far": False}
        except Exception as e:  # noqa: BLE001
            print(f"  [tempo-native] 跳过：{type(e).__name__}: {e}")

    # --- verify by re-measuring the OUTPUT at the ORIGINAL alignment positions ----------
    # Two wrong ways, both of which produced numbers I had to retract:
    #   * re-aligning the output lets the aligner move boundaries (same file: 0.546 with the
    #     original boundaries, 0.827 re-aligned -- a 0.28 spread);
    #   * applying the original boundaries to a tempo-changed output misaligns instead.
    #     003_take1 was shrunk 7.745 -> 6.892 s, and comparing 7.745 s boundaries against
    #     6.892 s audio produced a fake "-0.205 regression".
    # Correct: scale the boundaries by the actual duration ratio. atempo is a global uniform
    # stretch, so the mora positions scale with it and no aligner freedom is involved.
    prep2 = jp.prepare_learner_audio(out_path)
    dur_in = float(sf.info(wav).duration)
    dur_out = float(sf.info(out_path).duration)
    scale = (dur_out / dur_in) if dur_in > 0 else 1.0
    gs = [[(a * scale, b * scale, ph) for (a, b, ph) in g] for g in groups]
    after = jp.mora_f0_st(prep2, gs)
    if len(after) == len(tmpl_rel):
        ok2 = np.isfinite(after)
        r_after = float(np.corrcoef(after[ok2] - np.nanmean(after[ok2]),
                                    tmpl_rel[ok2])[0, 1])
    else:
        r_after = float("nan")
    r_after_method = f"scaled-boundaries x{scale:.3f}"

    return {"utt": utt, "out": out_path, "sr": sr, "ctc_score": score, "mode": mode,
            "source": source,
            "r_before": r_before, "r_after": r_after,
            "r_after_method": r_after_method,
            "base_hz_before": med_before, "target_median_hz": med_after,
            "voiced_frac": float(voiced.mean()),
            "tempo": pre_tempo if pre_tempo is not None else tempo,
            "final_dur_s": round(float(sf.info(out_path).duration), 3),
            "dump_dir": dump_dir}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--utt", default=None,
                    help="one of the 100 JVS parallel sentences (uses the native template)")
    ap.add_argument("--text", default=None,
                    help="transcript for an arbitrary sentence; required when --utt is "
                         "absent or not in the 100-sentence DB")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", choices=["offset", "replace"], default="offset",
                    help="offset = smooth correction added to the learner's F0 (keeps "
                         "within-mora melody); replace = one value per mora (legacy)")
    ap.add_argument("--max-st", type=float, default=6.0,
                    help="cap on the per-mora correction in semitones")
    ap.add_argument("--engine", choices=["world", "psola", "bigvgan"], default="psola",
                    help="psola = move original grains; untouched regions stay bit-exact "
                         "and sound like the original (DEFAULT). world = WORLD "
                         "analysis/synthesis; the re-synthesis itself changes the "
                         "waveform/phase even with zero correction (identity test corr "
                         "0.26 / SNR -2.3 dB vs PSOLA 1.00 / 193.7 dB) and on quiet "
                         "recordings adds an audible buzzy/covered texture. bigvgan = "
                         "experimental neural vocoder after WORLD (needs SEEDVC_ROOT).")
    ap.add_argument("--tempo-native", action="store_true",
                    help="after the pitch fix, move toward the native speaking rate "
                         "(ratio capped at %.1fx; pitch preserved)" % TEMPO_MAX)
    ap.add_argument("--tempo-strength", type=float, default=None,
                    help="force a fixed strength (0..1). Omit for the ADAPTIVE policy: "
                         f"gentle near native (<= {TEMPO_NEAR}x -> {TEMPO_S_NEAR}), "
                         f"aggressive when far (>= {TEMPO_FAR}x -> {TEMPO_S_FAR}), "
                         "clamped beyond, and never reaching native exactly")
    ap.add_argument("--tempo-first", action="store_true",
                    help="stretch BEFORE the pitch repair instead of after (tests which "
                         "order produces fewer artefacts)")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="how much of the correction to apply, 0..1 (default 1.0 = full, "
                         "single pass with PSOLA). Lower = less corrected")
    ap.add_argument("--max-shift-st", type=float, default=8.0,
                    help="hard cap on the applied offset in semitones (default 8.0, i.e. "
                         "effectively full correction). Do not iterate full correction.")
    ap.add_argument("--curve", choices=["linear", "log"], default="linear",
                    help="response curve for the field before strength/cap")
    ap.add_argument("--tau-st", type=float, default=1.0,
                    help="log curve scale (semitones), used with --curve log")
    ap.add_argument("--deadzone-st", type=float, default=0.0,
                    help="ignore |field| below this (semitones); 0 = disabled")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.wav)),
                                f"{os.path.splitext(os.path.basename(a.wav))[0]}_pitchfix.wav")
    r = repair(a.wav, a.utt, out, mode=a.mode, max_st=a.max_st, engine=a.engine,
               tempo_native=a.tempo_native, tempo_strength=a.tempo_strength,
               tempo_first=a.tempo_first, text=a.text, strength=a.strength,
               max_shift_st=a.max_shift_st, curve=a.curve, tau_st=a.tau_st,
               deadzone_st=a.deadzone_st)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    print(f"\n轮廓相关：修复前 {r['r_before']:+.3f} -> 修复后 {r['r_after']:+.3f}")
    print(f"音高基准保留：{r['base_hz_before']:.1f} Hz -> 目标中位 "
          f"{r['target_median_hz']:.1f} Hz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
