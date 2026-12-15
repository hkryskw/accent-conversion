#!/usr/bin/env python3
"""Did the repair actually delete/lose 「など」? Measure instead of guessing.

ASR is not usable as evidence here: Whisper omits など on the ORIGINAL take too, so
"ASR identical before/after" was a weak check. Instead compare the two signals directly:
  * per-mora RMS energy  -- did a mora's energy collapse?
  * per-mora spectral envelope -- WORLD keeps the envelope, so a vanished word would
    show up as an envelope change, not a pitch change
  * the imposed F0 around など -- a large downward jump can make a short syllable sound
    swallowed even when the envelope is intact
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
D = os.path.join(AC, "samples")
SRC = os.path.join(D, "VOICEACTRESS100_003_standard_take3.wav")
FIX = os.path.join(D, "VOICEACTRESS100_003_standard_take3_pitchfix.wav")
tmpl = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"),
               allow_pickle=True)[UTT]

# where is など? text: ...業界団体などに関連する...
# morae: 21 ta, 22 i, 23 na, 24 do, 25 ni
TARGET_MORAE = [21, 22, 23, 24, 25]
NAMES = {21: "タ", 22: "イ", 23: "ナ", 24: "ド", 25: "ニ"}

prep = jp.prepare_learner_audio(SRC)
spans, _ = align(prep, TEXT, CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
print(f"morae aligned: {len(groups)}\n")

y0, sr = sf.read(SRC, dtype="float64")
y1, sr1 = sf.read(FIX, dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
if y1.ndim > 1:
    y1 = y1.mean(axis=1)
print(f"original {len(y0)/sr:.3f}s @ {sr}   repaired {len(y1)/sr1:.3f}s @ {sr1}\n")

# WORLD analysis of both, at 16 kHz for a common frame grid
def world_feats(path, sr_out=16000):
    y, s = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if s != sr_out:
        import librosa
        y = librosa.resample(y, orig_sr=s, target_sr=sr_out)
        s = sr_out
    f0, t = pw.harvest(y, s, f0_floor=60, f0_ceil=500, frame_period=5.0)
    sp = pw.cheaptrick(y, f0, t, s)
    return y, s, f0, sp, t

y_a, s, f0_a, sp_a, t = world_feats(SRC)
y_b, _, f0_b, sp_b, t2 = world_feats(FIX, s)
n = min(len(f0_a), len(f0_b))
f0_a, f0_b = f0_a[:n], f0_b[:n]
sp_a, sp_b = sp_a[:n], sp_b[:n]

print(f"{'#':>3} {'mora':>5} {'dur_ms':>7} {'rms_src':>9} {'rms_fix':>9} "
      f"{'Δrms_dB':>8} {'env_corr':>9} {'f0_src':>7} {'f0_fix':>7}")
for i, g in enumerate(groups):
    a, b = g[0][0], g[-1][1]
    sel = (t[:n] >= a) & (t[:n] < b)
    if sel.sum() < 1:
        continue
    i0, i1 = int(a * s), int(b * s)
    seg0 = y_a[i0:i1] if i0 < len(y_a) else np.zeros(1)
    i0b, i1b = int(a * s), int(b * s)
    seg1 = y_b[i0b:i1b] if i0b < len(y_b) else np.zeros(1)
    r0 = float(np.sqrt((seg0 ** 2).mean()) + 1e-12)
    r1 = float(np.sqrt((seg1 ** 2).mean()) + 1e-12)
    ddb = 20 * np.log10(r1 / r0)
    env0 = sp_a[sel].mean(axis=0)
    env1 = sp_b[sel].mean(axis=0)
    ec = float(np.corrcoef(np.log(env0 + 1e-12), np.log(env1 + 1e-12))[0, 1])
    f0s = float(np.median(f0_a[sel][f0_a[sel] > 0])) if (f0_a[sel] > 0).any() else 0.0
    f0f = float(np.median(f0_b[sel][f0_b[sel] > 0])) if (f0_b[sel] > 0).any() else 0.0
    mark = ""
    if i + 1 in TARGET_MORAE:
        mark = f"   <-- {NAMES[i+1]}"
    if abs(ddb) > 3 or ec < 0.9:
        mark += "  !!"
    print(f"{i+1:3d} {'':5} {(b-a)*1000:7.0f} {r0:9.4f} {r1:9.4f} {ddb:+8.2f} "
          f"{ec:9.4f} {f0s:7.1f} {f0f:7.1f}{mark}")

print(f"\n全段 RMS: src={np.sqrt((y_a**2).mean()):.4f} fix={np.sqrt((y_b**2).mean()):.4f}")
print(f"全段包络相关: "
      f"{np.corrcoef(np.log(sp_a.mean(axis=0)+1e-12), np.log(sp_b.mean(axis=0)+1e-12))[0,1]:.4f}")
