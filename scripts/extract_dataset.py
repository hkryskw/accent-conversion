#!/usr/bin/env python3
"""Stage-1 dataset: phone-level durations + F0 + HTS context for all JVS speakers.

Inputs (all shipped with JVS, verified 1:1 aligned):
  <spk>/<subset>/lab/mon/<utt>.lab   -> "start end phone"
  <spk>/<subset>/lab/ful/<utt>.lab   -> "start end HTS_full_context"
  <spk>/<subset>/wav24kHz16bit/<utt>.wav

Outputs:
  dataset/phones/<spk>.parquet  one row per phone:
      utt_id spk_id gender subset idx phone start end dur_ms log_dur
      f0_hz f0_st  pos_in_utt  a_prev a_cur a_next  f_mora f_ap  j_pos j_len  k_pos k_len
  dataset/utts/<spk>.parquet    one row per utterance (text, totals, speaker stats)
  dataset/speakers.parquet      per-speaker median F0 / speech rate

F0 is measured with gender-conditioned Praat ranges (male ceiling 250 Hz) because a
500 Hz ceiling doubles the pitch of low male voices (jvs001 measured 167 Hz vs the
true ~120 Hz).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import parselmouth
import soundfile as sf

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
AC = "/mnt/d/自研模型/accent-conversion"
OUT = os.path.join(AC, "dataset")
SUBSETS = ("parallel100", "nonpara30")
SPEAKERS = [f"jvs{i:03d}" for i in range(1, 101)]
EXCLUDE = {"jvs030", "jvs074", "jvs089"}  # each missing one parallel100 wav

# Ceilings are deliberately tight on the male side: a 120 Hz male voice is doubled to
# 240 Hz by Praat unless the ceiling excludes it (jvs001 reads 159 Hz at ceiling 250
# but 120 Hz at ceiling 200). Females are floored at 120 Hz for the mirror reason.
F0_RANGE = {"M": (60, 200), "F": (120, 420)}


def parse_gender(path=os.path.join(ROOT, "gender_f0range.txt")):
    table = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            p = line.split()
            if i == 0 or len(p) < 4:
                continue
            table[p[0]] = {"gender": p[1], "f0_min": float(p[2]), "f0_max": float(p[3])}
    return table


def parse_mon(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            a = s.split()
            rows.append((float(a[0]), float(a[1]), a[2]))
    return rows


def parse_ful(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            a = s.split()
            rows.append((float(a[0]), float(a[1]), a[2]))
    return rows


def ctx_fields(ctx):
    """Extract the integers we care about from an HTS full-context label."""
    def grab(key):
        m = re.search(rf"/{key}:([^/]+)", ctx)
        return m.group(1) if m else ""

    a = grab("A")
    a_nums = [int(x) for x in re.findall(r"-?\d+", a)] if a else []
    a3 = (a_nums + [0, 0, 0])[:3]

    f = grab("F")
    f_m = re.match(r"(\d+)_(\d+)", f) if f else None
    f_mora, f_ap = (int(f_m.group(1)), int(f_m.group(2))) if f_m else (0, 0)

    j = grab("J")
    j_m = re.match(r"(\d+)_(\d+)", j) if j else None
    j_pos, j_len = (int(j_m.group(1)), int(j_m.group(2))) if j_m else (0, 0)

    k = grab("K")
    k_nums = [int(x) for x in re.findall(r"\d+", k)] if k else []
    k3 = (k_nums + [0, 0, 0])[:3]

    return dict(a_prev=a3[0], a_cur=a3[1], a_next=a3[2],
                f_mora=f_mora, f_ap=f_ap, j_pos=j_pos, j_len=j_len,
                k_cur=k3[0], k_total=k3[1], k_phones=k3[2])


def f0_track(wav, gender):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    lo, hi = F0_RANGE.get(gender, (60, 400))
    pitch = parselmouth.Sound(y, sampling_frequency=sr).to_pitch(
        pitch_floor=lo, pitch_ceiling=hi, time_step=0.01)
    f0 = pitch.selected_array["frequency"].astype(np.float32)
    times = pitch.xs()
    return f0, times


def phone_f0(f0, times, start, end):
    if f0.size == 0:
        return 0.0
    lo = np.searchsorted(times, start, side="left")
    hi = np.searchsorted(times, end, side="right")
    seg = f0[lo:hi]
    seg = seg[seg > 0]
    return float(np.mean(seg)) if seg.size else 0.0


def process_speaker(spk, gender_table):
    g = gender_table.get(spk, {}).get("gender", "U")
    phone_rows, utt_rows = [], []
    for subset in SUBSETS:
        base = os.path.join(ROOT, spk, subset)
        wav_dir = os.path.join(base, "wav24kHz16bit")
        mon_dir = os.path.join(base, "lab", "mon")
        ful_dir = os.path.join(base, "lab", "ful")
        if not os.path.isdir(wav_dir):
            continue
        trans = {}
        tpath = os.path.join(base, "transcripts_utf8.txt")
        if os.path.exists(tpath):
            with open(tpath, encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        uid, t = line.split(":", 1)
                        trans[uid.strip()] = t.strip()

        for wav in sorted(glob.glob(os.path.join(wav_dir, "*.wav"))):
            utt = os.path.basename(wav)[:-4]
            mon_p = os.path.join(mon_dir, utt + ".lab")
            ful_p = os.path.join(ful_dir, utt + ".lab")
            if not (os.path.exists(mon_p) and os.path.exists(ful_p)):
                continue
            mon = parse_mon(mon_p)
            ful = parse_ful(ful_p)
            if len(mon) != len(ful):
                print(f"[warn] {spk}/{utt}: mon={len(mon)} ful={len(ful)}", flush=True)
                continue
            try:
                f0, times = f0_track(wav, g)
            except Exception as e:
                print(f"[warn] {spk}/{utt}: f0 failed {e}", flush=True)
                continue

            utt_id = f"{spk}_{subset}_{utt}"
            n = 0
            for idx, ((s, e, ph), (_, _, ctx)) in enumerate(zip(mon, ful)):
                dur = max(e - s, 1e-4)
                cf = ctx_fields(ctx)
                hz = phone_f0(f0, times, s, e)
                phone_rows.append({
                    "utt_id": utt_id, "spk_id": spk, "gender": g, "subset": subset,
                    "idx": idx, "phone": ph, "start": round(s, 3), "end": round(e, 3),
                    "dur_ms": round(dur * 1000, 2), "f0_hz": round(hz, 2),
                    **cf,
                })
                n += 1
            total = mon[-1][1] if mon else 0.0
            utt_rows.append({
                "utt_id": utt_id, "spk_id": spk, "gender": g, "subset": subset,
                "n_phones": n, "dur_s": round(total, 3),
                "text": trans.get(utt, ""),
            })
    return spk, phone_rows, utt_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit-utts", type=int, default=0,
                    help="debug: only first N utterances per speaker")
    args = ap.parse_args()

    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor, as_completed

    os.makedirs(os.path.join(args.out, "phones"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "utts"), exist_ok=True)

    gender_table = parse_gender()
    speakers = args.speakers or [s for s in SPEAKERS if s not in EXCLUDE]
    print(f"[dataset] speakers={len(speakers)} workers={args.workers}")

    all_phone_counts = {}
    all_utt_counts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_speaker, spk, gender_table): spk for spk in speakers}
        for i, fut in enumerate(as_completed(futs), 1):
            spk, prows, urows = fut.result()
            if not prows:
                print(f"[warn] {spk}: no data")
                continue
            pd.DataFrame(prows).to_parquet(
                os.path.join(args.out, "phones", f"{spk}.parquet"), index=False)
            pd.DataFrame(urows).to_parquet(
                os.path.join(args.out, "utts", f"{spk}.parquet"), index=False)
            all_phone_counts[spk] = len(prows)
            all_utt_counts[spk] = len(urows)
            if i % 10 == 0 or i == len(speakers):
                print(f"  [{i}/{len(speakers)}] {spk}: {len(prows)} phones, "
                      f"{len(urows)} utts", flush=True)

    # per-speaker stats (speaker conditioning features)
    stats = []
    for spk in sorted(all_phone_counts):
        p = pd.read_parquet(os.path.join(args.out, "phones", f"{spk}.parquet"))
        u = pd.read_parquet(os.path.join(args.out, "utts", f"{spk}.parquet"))
        voiced = p.loc[p.f0_hz > 0, "f0_hz"]
        stats.append({
            "spk_id": spk,
            "gender": p.gender.iloc[0],
            "n_utts": len(u),
            "n_phones": len(p),
            "median_f0": float(voiced.median()) if len(voiced) else 0.0,
            "mean_phone_ms": float(p.dur_ms.mean()),
            "phones_per_sec": float(len(p) / u.dur_s.sum()),
            "voiced_ratio": float((p.f0_hz > 0).mean()),
        })
    spk_df = pd.DataFrame(stats).sort_values("spk_id")
    spk_df.to_parquet(os.path.join(args.out, "speakers.parquet"), index=False)

    print("\n=== speakers ===")
    print(spk_df.to_string(index=False))
    print(f"\nTOTAL utts={sum(all_utt_counts.values())} "
          f"phones={sum(all_phone_counts.values())}")


if __name__ == "__main__":
    main()
