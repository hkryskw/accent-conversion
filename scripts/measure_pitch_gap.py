#!/usr/bin/env python3
"""Measure median F0 of the native (jvs001/1-10) and learner (s01-s10) recordings
to decide the pitch-normalisation shift for the upper-bound synthesis."""
import json
import os

import numpy as np
import parselmouth
import soundfile as sf

JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"
USER = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"


def median_f0(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    p = snd.to_pitch(pitch_floor=60, pitch_ceiling=500, time_step=0.01)
    f0 = p.selected_array["frequency"]
    v = f0[f0 > 0]
    if v.size < 10:
        return None, None
    return float(np.median(v)), float(len(y) / sr)


def main():
    rows = []
    print(f"{'take':6}{'nat_medF0':>10}{'usr_medF0':>10}{'semitones':>11}{'nat_dur':>9}{'usr_dur':>9}")
    for i in range(1, 11):
        nat = os.path.join(JVS, f"VOICEACTRESS100_{i:03d}.wav")
        usr = os.path.join(USER, f"s{i:02d}.wav")
        nf, nd = median_f0(nat)
        uf, ud = median_f0(usr)
        st = 12 * np.log2(uf / nf) if (nf and uf) else None
        rows.append({"take": i, "native_f0": nf, "user_f0": uf,
                     "semitones": round(st, 3) if st else None,
                     "native_dur": round(nd, 3), "user_dur": round(ud, 3)})
        print(f"{i:<6}{nf:>10.1f}{uf:>10.1f}{(st if st else float('nan')):>11.2f}{nd:>9.2f}{ud:>9.2f}")

    nf0 = np.mean([r["native_f0"] for r in rows])
    uf0 = np.mean([r["user_f0"] for r in rows])
    print(f"\nmean native F0={nf0:.1f}Hz  mean user F0={uf0:.1f}Hz  "
          f"global shift={12*np.log2(uf0/nf0):+.2f} semitones")
    with open(os.path.join(USER, "pitch_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "mean_native_f0": nf0, "mean_user_f0": uf0,
                   "global_semitones": round(float(12 * np.log2(uf0 / nf0)), 3)},
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
