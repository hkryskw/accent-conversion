#!/usr/bin/env python3
"""Upper-bound synthesis (no training): native jvs001 audio supplies content,
prosody and tempo; the learner's own recording supplies only timbre.

  source = jvs001/parallel100/NN.wav      (native Japanese prosody + native tempo)
  target = my_shadowing_16k/sNN.wav       (learner timbre)
  style  = OFF  -> timbre conversion only, source prosody/content preserved

Two variants:
  noshift : source used as-is
  shift   : source pitch-shifted to the learner's median F0 (octave-safe, ceiling 200 Hz)

This is the ceiling of "learner timbre + native actress prosody" without any
duration/F0 model.
"""
import argparse
import json
import os
import sys

import librosa
import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
SEEDVC = "/mnt/d/自研模型/seed-vc"
JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"
USER = os.path.join(AC, "my_shadowing_16k")
OUT = os.path.join(AC, "baseline_outputs")
FLOOR, CEIL = 60, 200  # male range; ceiling 500 causes octave doubling on jvs001


def median_f0(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y, sampling_frequency=sr).to_pitch(
        pitch_floor=FLOOR, pitch_ceiling=CEIL, time_step=0.01)
    v = p.selected_array["frequency"]
    v = v[v > 0]
    return float(np.median(v)) if v.size > 10 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--diffusion-steps", type=int, default=25)
    ap.add_argument("--variants", nargs="+", default=["noshift", "shift"])
    args = ap.parse_args()

    # ---- prepare sources
    jobs = []
    for i in range(1, 11):
        nat = os.path.join(JVS, f"VOICEACTRESS100_{i:03d}.wav")
        usr = os.path.join(USER, f"s{i:02d}.wav")
        if not (os.path.exists(nat) and os.path.exists(usr)):
            print(f"[skip] take {i}: missing native/user")
            continue
        nf, uf = median_f0(nat), median_f0(usr)
        st = 12 * np.log2(uf / nf) if (nf and uf) else 0.0
        jobs.append({"take": i, "native": nat, "user": usr, "nat_f0": nf,
                     "usr_f0": uf, "semitones": float(np.clip(st, -6, 6))})

    print(f"{'take':5}{'natF0':>8}{'usrF0':>8}{'semi':>7}")
    for j in jobs:
        print(f"{j['take']:<5}{j['nat_f0']:>8.1f}{j['usr_f0']:>8.1f}{j['semitones']:>7.2f}")

    # ---- shifted sources
    src_shift_dir = os.path.join(OUT, "upper_bound_src_shifted")
    os.makedirs(src_shift_dir, exist_ok=True)
    for j in jobs:
        y, sr = sf.read(j["native"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        y2 = librosa.effects.pitch_shift(y, sr=sr, n_steps=j["semitones"])
        p = os.path.join(src_shift_dir, f"src_s{j['take']:02d}.wav")
        sf.write(p, y2, sr)
        j["shifted"] = p

    # ---- inference (single model load)
    sys.path.insert(0, SEEDVC)
    os.chdir(SEEDVC)
    import inference_v2 as iv2
    import argparse as ap2

    ns = ap2.Namespace(
        diffusion_steps=args.diffusion_steps, length_adjust=1.0,
        intelligibility_cfg_rate=0.7, similarity_cfg_rate=0.7,
        top_p=0.9, temperature=1.0, repetition_penalty=1.0,
        convert_style=False, anonymization_only=False, compile=False,
        cfm_checkpoint_path=None, ar_checkpoint_path=None,
    )

    for variant in args.variants:
        out_dir = os.path.join(OUT, f"upper_bound_{variant}")
        os.makedirs(out_dir, exist_ok=True)
        for j in jobs:
            src = j["native"] if variant == "noshift" else j["shifted"]
            import torch
            torch.manual_seed(args.seed + j["take"])
            audio = iv2.convert_voice_v2(src, j["user"], ns)
            if audio is None:
                print(f"[fail] {variant} take {j['take']}")
                continue
            sr, wav = audio
            p = os.path.join(out_dir, f"conv_s{j['take']:02d}.wav")
            sf.write(p, wav, sr)
            print(f"[ok] {variant} take {j['take']} -> {p}")

    with open(os.path.join(OUT, "upper_bound_info.json"), "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)
    print("\ninfo ->", os.path.join(OUT, "upper_bound_info.json"))


if __name__ == "__main__":
    main()
