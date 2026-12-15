#!/usr/bin/env python3
"""End-to-end accent repair: flat こころ -> standard nakadaka, in the learner's voice.

  1. VITS (jvs001, accent-aware) synthesises こころ with the standard accent
  2. Seed-VC converts it to the learner's timbre with SELF-reference
  3. the word is spliced back into the original recording with a 20 ms cross-fade
Then the F0 drop is re-measured to prove the accent actually changed.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402

INBOX = os.path.join(AC, "test_inbox")
OUT = os.path.join(AC, "baseline_outputs", "accent_repair")
os.makedirs(OUT, exist_ok=True)
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
SRC = os.path.join(INBOX, "kokoro_correct.wav")
WORD = "こころ"


def tts(text, out):
    code = f"""
import soundfile as sf, torch, glob, os
from espnet2.bin.tts_inference import Text2Speech
B='/mnt/d/自研模型/espnet_models/jvs001_vits'
cfg=glob.glob(os.path.join(B,'**','config.yaml'),recursive=True)[0]
ck=glob.glob(os.path.join(B,'**','*.pth'),recursive=True)[0]
t=Text2Speech(train_config=cfg, model_file=ck, device='cuda')
with torch.no_grad():
    o=t({text!r})
sf.write({out!r}, o['wav'].cpu().numpy(), t.fs)
print('tts ok')
"""
    r = subprocess.run(["/root/espnet-env/bin/python", "-c", code],
                       capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip()[-300:])
    return os.path.exists(out)


def seedvc(src, ref, outdir):
    os.makedirs(outdir, exist_ok=True)
    subprocess.run(["/root/ac-env/bin/python", "inference.py", "--source", src,
                    "--target", ref, "--output", outdir, "--diffusion-steps", "30",
                    "--fp16", "True"], cwd="/mnt/d/自研模型/seed-vc",
                   capture_output=True, text=True)
    f = sorted(glob.glob(os.path.join(outdir, "*.wav")))
    return f[-1] if f else None


def word_f0(path, text):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(path, text, CTC)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=350, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    hz, cur = [], []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        cur.append(s)
        if s["phone"] in ("a", "i", "u", "e", "o", "N", "cl"):
            a, b = cur[0]["start"], cur[-1]["end"]
            m = (xs >= a) & (xs < b) & (f0 > 0)
            hz.append(float(np.median(f0[m])) if m.sum() >= 2 else np.nan)
            cur = []
    hz = np.array([h for h in hz if not np.isnan(h)])
    if len(hz) < 2:
        return None, None
    st = 12 * np.log2(hz / 100.0)
    d = np.diff(st)
    return float(d.min()), hz


def main():
    tts_path = os.path.join(OUT, "tts_kokoro.wav")
    if not tts( WORD, tts_path):
        raise SystemExit("TTS failed")
    print("tts:", sf.info(tts_path).duration, "s")

    vc = seedvc(tts_path, SRC, os.path.join(OUT, "sv"))
    print("seed-vc ->", os.path.basename(vc) if vc else None)
    if not vc:
        raise SystemExit("Seed-VC failed")

    y_o, sr = sf.read(SRC, dtype="float32")
    y_r, sr2 = sf.read(vc, dtype="float32")
    if y_o.ndim > 1:
        y_o = y_o.mean(axis=1)
    if y_r.ndim > 1:
        y_r = y_r.mean(axis=1)
    if sr2 != sr:
        import librosa
        y_r = librosa.resample(y_r, orig_sr=sr2, target_sr=sr)

    sp_o, _ = align(SRC, WORD, CTC)
    t0 = next(s["start"] for s in sp_o if s["start"] is not None and s["phone"] != "sil")
    t1 = max(s["end"] for s in sp_o if s["end"] is not None and s["phone"] != "sil")
    a, b = int(t0 * sr), int(t1 * sr)
    print(f"word window in original: {t0:.3f}-{t1:.3f}s ({t1-t0:.2f}s)")

    seg = y_r[: int((t1 - t0) * sr)] if len(y_r) > (t1 - t0) * sr else y_r
    seg = np.interp(np.linspace(0, 1, b - a), np.linspace(0, 1, len(seg)), seg)
    ro = float(np.sqrt(np.mean(y_o[a:b].astype("float64") ** 2)) + 1e-12)
    rs = float(np.sqrt(np.mean(seg.astype("float64") ** 2)) + 1e-12)
    seg = seg * (ro / rs)

    L = int(0.020 * sr)
    w = np.hanning(2 * L)[:L]
    ramp = np.concatenate([w, np.ones(max(0, len(seg) - 2 * L)), w[::-1]])[: len(seg)]
    out = y_o.copy()
    out[a:b] = out[a:b] * (1 - ramp) + seg * ramp
    p = os.path.join(OUT, "5_accent_repaired.wav")
    sf.write(p, out, sr)

    d0, hz0 = word_f0(SRC, WORD)
    d1, hz1 = word_f0(p, WORD)
    print(f"\nbefore: per-mora F0 {np.round(hz0,1).tolist()}  max drop {d0:+.2f} st")
    print(f"after : per-mora F0 {np.round(hz1,1).tolist()}  max drop {d1:+.2f} st")
    print(f"peak={np.abs(out).max():.3f}  untouched samples identical: "
          f"{np.array_equal(out[:a-L], y_o[:a-L]) and np.array_equal(out[b+L:], y_o[b+L:])}")
    print("output:", p)


if __name__ == "__main__":
    main()
