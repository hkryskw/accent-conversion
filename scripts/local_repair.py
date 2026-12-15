#!/usr/bin/env python3
"""Local-mora surgery with self-reference timbre.

  1. Seed-VC is given the CURRENT recording as the reference (self-reference), so the
     device/room/voice state match exactly.
  2. The wrong and the repaired audio are both phone-aligned with the session CTC model.
  3. Only the wrong word (+1 phone of context) is replaced, with local RMS matching and
     a 20 ms Hann cross-fade; everything outside the window stays bit-identical.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from align_phones import align  # noqa: E402

OUT = os.path.join(AC, "baseline_outputs", "local_repair")
os.makedirs(OUT, exist_ok=True)
ORIG = "/mnt/d/自研模型/test-audio/後ろにみってください.wav"
TTS = os.path.join(AC, "baseline_outputs", "tts_mid", "mitte_correct.wav")
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
WRONG = "うしろにみってください"
RIGHT = "うしろにみてください"


def run_seedvc(src, ref, outdir):
    os.makedirs(outdir, exist_ok=True)
    cmd = ["/root/ac-env/bin/python", "inference.py", "--source", src, "--target", ref,
           "--output", outdir, "--diffusion-steps", "30", "--fp16", "True"]
    subprocess.run(cmd, cwd="/mnt/d/自研模型/seed-vc", capture_output=True, text=True)
    f = sorted(glob.glob(os.path.join(outdir, "*.wav")))
    return f[-1] if f else None


def concat_xfade(a, b, L):
    """Join two signals with an L-sample Hann cross-fade."""
    if len(a) < L or len(b) < L:
        return np.concatenate([a, b])
    w = np.hanning(2 * L)[:L]
    head, tail = a[:-L], a[-L:]
    b_head, b_tail = b[:L], b[L:]
    return np.concatenate([head, tail * (1 - w) + b_head * w, b_tail])


def snap_to_low_energy(y, sr, t, radius=0.03):
    """Move a boundary to the quietest point within +-radius (avoid cutting a vowel)."""
    a = max(0, int((t - radius) * sr))
    b = min(len(y), int((t + radius) * sr))
    if b <= a:
        return t
    hop = int(0.005 * sr)
    best, best_e = t, 1e9
    for i in range(a, max(a + 1, b - hop), hop):
        e = float(np.sqrt(np.mean(y[i:i + hop].astype("float64") ** 2)))
        if e < best_e:
            best_e, best = e, i / sr
    return best


def main():
    y_o, sr = sf.read(ORIG, dtype="float32")
    if y_o.ndim > 1:
        y_o = y_o.mean(axis=1)

    print("=== 1. self-reference Seed-VC ===")
    selfref = run_seedvc(TTS, ORIG, os.path.join(OUT, "sv_selfref"))
    print(f"  -> {selfref}")
    y_r, sr_r = sf.read(selfref, dtype="float32")
    if y_r.ndim > 1:
        y_r = y_r.mean(axis=1)
    if sr_r != sr:
        import librosa
        y_r = librosa.resample(y_r, orig_sr=sr_r, target_sr=sr)

    print("=== 2. phone alignment of both ===")
    sp_w, _ = align(ORIG, WRONG, CTC)
    sp_r, _ = align(selfref, RIGHT, CTC)
    cl_idx = [i for i, s in enumerate(sp_w) if s["phone"] == "cl"]
    print(f"  wrong: {len(sp_w)} phones, cl at {cl_idx}")
    print(f"  repaired: {len(sp_r)} phones")

    # locate the word containing the sokuon: expand to neighbouring phones
    if not cl_idx:
        raise SystemExit("no cl found in the wrong take")
    i = cl_idx[0]
    lo = max(0, i - 2)
    hi = min(len(sp_w) - 1, i + 2)
    t0, t1 = sp_w[lo]["start"], sp_w[hi]["end"]
    t0 = snap_to_low_energy(y_o, sr, t0)
    t1 = snap_to_low_energy(y_o, sr, t1)
    print(f"  surgery window in the original: {t0:.3f}-{t1:.3f}s "
          f"({(t1-t0)*1000:.0f} ms), phones {lo}..{hi}")

    # same word in the repaired audio: align by phone index shifted by the removed cl
    lo_r = max(0, lo)
    hi_r = min(len(sp_r) - 1, hi - 1)
    r0, r1 = sp_r[lo_r]["start"], sp_r[hi_r]["end"]
    r0 = snap_to_low_energy(y_r, sr, r0)
    r1 = snap_to_low_energy(y_r, sr, r1)
    print(f"  matching window in the repaired audio: {r0:.3f}-{r1:.3f}s")

    print("=== 3. local RMS match + 20 ms Hann cross-fade ===")
    seg = y_r[int(r0 * sr):int(r1 * sr)].copy()
    seg_o = y_o[int(t0 * sr):int(t1 * sr)]
    rms_o = float(np.sqrt(np.mean(seg_o.astype("float64") ** 2)) + 1e-12)
    rms_s = float(np.sqrt(np.mean(seg.astype("float64") ** 2)) + 1e-12)
    seg = seg * (rms_o / rms_s)
    print(f"  RMS {20*np.log10(rms_s+1e-12):.1f} -> {20*np.log10(rms_o+1e-12):.1f} dBFS "
          f"(gain x{rms_o/rms_s:.2f})")

    L = int(0.020 * sr)
    head = y_o[: int(t0 * sr)]
    tail = y_o[int(t1 * sr):]
    out = concat_xfade(concat_xfade(head, seg, L), tail, L)
    p = os.path.join(OUT, "4_local_repaired.wav")
    sf.write(p, out, sr)
    print(f"  wrote {p}  ({len(out)/sr:.2f}s, original {len(y_o)/sr:.2f}s)")

    # integrity: untouched regions must be bit-identical
    n_head = len(head) - L
    same_head = np.array_equal(out[:n_head], y_o[:n_head])
    n_tail = len(tail) - L
    same_tail = np.array_equal(out[-n_tail:], y_o[-n_tail:])
    print(f"  untouched head identical: {same_head}   untouched tail identical: {same_tail}")
    print(f"  peak={np.abs(out).max():.3f}  rms={20*np.log10(np.sqrt((out**2).mean())+1e-12):.1f} dBFS")


if __name__ == "__main__":
    main()
