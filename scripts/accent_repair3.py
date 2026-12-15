#!/usr/bin/env python3
"""Accent repair with EXPLICIT F0 reconstruction.

TTS -> self-reference Seed-VC -> WORLD F0 transplant -> local splice.

The accent (a 2-3 semitone drop) is exactly what Seed-VC destroys, so it is re-imposed
with WORLD after the timbre conversion: shape comes from the TTS contour, absolute pitch
from the learner's own statistics.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pyworld as pw
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402

INBOX = os.path.join(AC, "test_inbox")
BASE = os.path.join(AC, "baseline_outputs", "accent_repair2")
OUT = os.path.join(AC, "baseline_outputs", "accent_repair3")
os.makedirs(OUT, exist_ok=True)
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
SRC = os.path.join(INBOX, "kokoro_correct.wav")
TTS = os.path.join(BASE, "tts_clause.wav")
CLAUSE, WORD = "こころが", "こころ"
FS, FP = 22050, 5.0


def load(p, fs=FS):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != fs:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=fs)
    return y.astype(np.float64)


def f0_stats(y):
    f0, t = pw.dio(y, FS, frame_period=FP)
    f0 = pw.stonemask(y, f0, t, FS)
    v = f0[f0 > 0]
    return f0, t, (float(np.mean(np.log(v))), float(np.std(np.log(v))))


def main():
    y_tts = load(TTS)
    y_user = load(SRC)
    vc = sorted(glob.glob(os.path.join(BASE, "sv", "*.wav")))
    if not vc:
        raise SystemExit("no Seed-VC output")
    y_vc = load(vc[-1])
    print(f"tts {len(y_tts)/FS:.2f}s  vc {len(y_vc)/FS:.2f}s  user {len(y_user)/FS:.2f}s")

    f0_t, _, st_tts = f0_stats(y_tts)
    f0_v, t_v, _ = f0_stats(y_vc)
    _, _, st_u = f0_stats(y_user)
    print(f"TTS  log-F0 mean/std {st_tts[0]:.3f}/{st_tts[1]:.3f} "
          f"({np.exp(st_tts[0]):.0f} Hz)")
    print(f"user log-F0 mean/std {st_u[0]:.3f}/{st_u[1]:.3f} "
          f"({np.exp(st_u[0]):.0f} Hz)")

    # contour of the TTS -> learner's range
    lf = np.where(f0_t > 0, np.log(np.maximum(f0_t, 1e-3)), np.nan)
    # SHIFT the contour into the learner's register but KEEP its amplitude.
    # Scaling by std_user/std_tts (0.143/0.288 = 0.5 here) would halve the accent drop,
    # which is the very thing we are trying to restore.
    mapped = np.exp((lf - st_tts[0]) + st_u[0])
    mapped[f0_t <= 0] = 0.0
    # resample the contour onto the VC frame grid
    src_idx = np.linspace(0, 1, len(mapped))
    dst_idx = np.linspace(0, 1, len(f0_v))
    mapped_v = np.interp(dst_idx, src_idx, np.where(mapped > 0, mapped, np.nan))
    voiced = f0_v > 0
    f0_new = np.where(voiced & ~np.isnan(mapped_v), mapped_v, 0.0)
    print(f"voiced frames kept: {int(voiced.sum())}/{len(voiced)}  "
          f"mapped F0 range {np.nanmin(mapped_v):.0f}-{np.nanmax(mapped_v):.0f} Hz")

    sp = pw.cheaptrick(y_vc, f0_v, t_v, FS)
    ap = pw.d4c(y_vc, f0_v, t_v, FS)
    y_new = pw.synthesize(f0_new, sp, ap, FS, FP)
    y_new = y_new.astype(np.float32)
    p_world = os.path.join(OUT, "vc_world.wav")
    sf.write(p_world, y_new, FS)
    print("world rebuilt ->", p_world)

    # splice the word from the rebuilt audio into the original
    sp_o, _ = align(SRC, WORD, CTC)
    vo = [s for s in sp_o if s["start"] is not None and s["phone"] not in ("sil", "pau")]
    a, b = int(vo[0]["start"] * FS), int(vo[-1]["end"] * FS)
    sp_c, _ = align(p_world, CLAUSE, CTC)
    keep = [s for s in sp_c if s["start"] is not None and s["phone"] not in ("sil", "pau")]
    vow, cut = 0, keep[-1]["end"]
    for s in keep:
        if s["phone"] in ("a", "i", "u", "e", "o"):
            vow += 1
            if vow == 3:
                cut = s["end"]
                break
    r0, r1 = keep[0]["start"], cut
    seg = y_new[int(r0 * FS):int(r1 * FS)].copy()
    ratio = (b - a) / max(len(seg), 1)
    print(f"word slot {(b-a)/FS:.2f}s  replacement {len(seg)/FS:.2f}s  ratio {ratio:.2f}")

    ro = float(np.sqrt(np.mean(y_user[a:b] ** 2)) + 1e-12)
    rs = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
    seg = seg * (ro / rs)
    L = int(0.020 * FS)
    w = np.hanning(2 * L)[:L]
    out = np.concatenate([y_user[:a - L],
                          y_user[a - L:a] * (1 - w) + seg[:L] * w,
                          seg[L:],
                          seg[-L:] * (1 - w) + y_user[b:b + L] * w,
                          y_user[b + L:]]).astype(np.float32)
    p_final = os.path.join(OUT, "7_accent_repaired.wav")
    sf.write(p_final, out, FS)

    def mora_f0(y):
        snd = parselmouth.Sound(y.astype("float64"), sampling_frequency=FS)
        pit = snd.to_pitch(pitch_floor=70, pitch_ceiling=400, time_step=0.005)
        xs, f = pit.xs(), pit.selected_array["frequency"]
        sps, _ = align(p_final if y is out else SRC, WORD, CTC)
        hz, cur = [], []
        for s in sps:
            if s["start"] is None or s["phone"] in ("sil", "pau"):
                continue
            cur.append(s)
            if s["phone"] in ("a", "i", "u", "e", "o", "N", "cl"):
                m = (xs >= cur[0]["start"]) & (xs < cur[-1]["end"]) & (f > 0)
                hz.append(float(np.median(f[m])) if m.sum() >= 2 else np.nan)
                cur = []
        return np.array(hz)

    h0, h1 = mora_f0(y_user), mora_f0(out)
    print(f"\nbefore per-mora {np.round(h0,1).tolist()}  "
          f"drop {np.diff(12*np.log2(h0/100)).min():+.2f} st")
    print(f"after  per-mora {np.round(h1,1).tolist()}  "
          f"drop {np.diff(12*np.log2(h1/100)).min():+.2f} st")
    print(f"        range {np.nanmin(h1):.0f}-{np.nanmax(h1):.0f} Hz  morae {len(h1)}")
    segm = out[max(0, a - 512):min(len(out), a + 512)].astype("float64")
    s = 20 * np.log10(np.abs(np.fft.rfft(segm * np.hanning(len(segm)))) + 1e-9)
    print(f"seam spectral step: {np.max(np.abs(np.diff(s))):.1f} dB")
    print("output:", p_final)


if __name__ == "__main__":
    main()
