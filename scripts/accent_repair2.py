#!/usr/bin/env python3
"""Accent repair, corrected per spec:
   clause-level TTS -> self-reference Seed-VC -> cut the word -> natural-length splice
No forced 2x stretch: the total duration is allowed to change.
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
OUT = os.path.join(AC, "baseline_outputs", "accent_repair2")
os.makedirs(OUT, exist_ok=True)
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
SRC = os.path.join(INBOX, "kokoro_correct.wav")
CLAUSE = "こころが"          # full clause so the TTS has context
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
print('tts ok', len(o['wav'])/t.fs)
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


def f0_of(path, text, upto=None):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(path, text, CTC)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=400, time_step=0.005)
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
            if upto and len(hz) >= upto:
                break
    return np.array(hz), spans


def concat_xfade(a, b, L):
    if len(a) < L or len(b) < L:
        return np.concatenate([a, b])
    w = np.hanning(2 * L)[:L]
    return np.concatenate([a[:-L], a[-L:] * (1 - w) + b[:L] * w, b[L:]])


def seam_jump(y, sr, t):
    a = int(max(0, (t - 0.02) * sr))
    b = int(min(len(y), (t + 0.02) * sr))
    if b - a < 256:
        return 0.0
    seg = y[a:b].astype("float64")[:512]
    s = 20 * np.log10(np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-9)
    return float(np.max(np.abs(np.diff(s))))


def main():
    tts_path = os.path.join(OUT, "tts_clause.wav")
    if not tts(CLAUSE, tts_path):
        raise SystemExit("TTS failed")
    print(f"tts clause {CLAUSE}: {sf.info(tts_path).duration:.2f}s")

    vc = seedvc(tts_path, SRC, os.path.join(OUT, "sv"))
    print("seed-vc ->", os.path.basename(vc) if vc else None)
    if not vc:
        raise SystemExit("Seed-VC failed")

    # the word segment inside the converted clause
    sp_c, _ = align(vc, CLAUSE, CTC)
    keep = [s for s in sp_c if s["phone"] not in ("sil", "pau") and s["start"] is not None]
    # こころ = first 3 morae -> take phones until the 3rd vowel ends
    vow, cut = 0, keep[-1]["end"]
    for s in keep:
        if s["phone"] in ("a", "i", "u", "e", "o"):
            vow += 1
            if vow == 3:
                cut = s["end"]
                break
    r0, r1 = keep[0]["start"], cut
    y_r, sr2 = sf.read(vc, dtype="float32")
    if y_r.ndim > 1:
        y_r = y_r.mean(axis=1)
    y_o, sr = sf.read(SRC, dtype="float32")
    if y_o.ndim > 1:
        y_o = y_o.mean(axis=1)
    if sr2 != sr:
        import librosa
        y_r = librosa.resample(y_r, orig_sr=sr2, target_sr=sr)
    seg = y_r[int(r0 * sr):int(r1 * sr)].copy()

    sp_o, _ = align(SRC, WORD, CTC)
    vo = [s for s in sp_o if s["start"] is not None and s["phone"] not in ("sil", "pau")]
    a, b = int(vo[0]["start"] * sr), int(vo[-1]["end"] * sr)
    ratio = (b - a) / max(len(seg), 1)
    print(f"original word {a/sr:.2f}-{b/sr:.2f}s ({(b-a)/sr:.2f}s)  "
          f"replacement {len(seg)/sr:.2f}s  ratio {ratio:.2f}")
    if 0.85 <= ratio <= 1.15 and abs(ratio - 1) > 0.02:
        print("  -> mild rubberband stretch allowed")
        tmp = os.path.join(OUT, "seg.wav")
        sf.write(tmp, seg, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-filter:a",
                        f"rubberband=tempo={ratio:.4f}:pitch=1.0:formant=preserved",
                        tmp.replace(".wav", "_s.wav")], check=True)
        seg, _ = sf.read(tmp.replace(".wav", "_s.wav"), dtype="float32")
    elif not (0.85 <= ratio <= 1.15):
        print("  -> outside the safe range: keep natural length, total duration changes")

    ro = float(np.sqrt(np.mean(y_o[a:b].astype("float64") ** 2)) + 1e-12)
    rs = float(np.sqrt(np.mean(seg.astype("float64") ** 2)) + 1e-12)
    seg = seg * (ro / rs)
    L = int(0.020 * sr)
    out = concat_xfade(concat_xfade(y_o[:a], seg, L), y_o[b:], L)
    p = os.path.join(OUT, "6_accent_repaired.wav")
    sf.write(p, out, sr)

    hz0, _ = f0_of(SRC, WORD)
    hz1, _ = f0_of(p, WORD)
    print(f"\nbefore  per-mora F0 {np.round(hz0,1).tolist()}  "
          f"range {np.nanmin(hz0):.0f}-{np.nanmax(hz0):.0f} Hz  drop "
          f"{12*np.log2(np.nanmin(np.diff(12*np.log2(hz0/100)))/1):+.2f}")
    print(f"after   per-mora F0 {np.round(hz1,1).tolist()}  "
          f"range {np.nanmin(hz1):.0f}-{np.nanmax(hz1):.0f} Hz")
    if len(hz1) >= 2:
        d = np.diff(12 * np.log2(hz1 / 100.0))
        print(f"        max drop {d.min():+.2f} st at mora {int(np.argmin(d))+1}")
    print(f"        morae detected: {len(hz1)}")
    print(f"seam jump: {seam_jump(out, sr, a/sr):.1f} dB")
    print(f"total duration {len(y_o)/sr:.2f}s -> {len(out)/sr:.2f}s")
    print("output:", p)


if __name__ == "__main__":
    main()
