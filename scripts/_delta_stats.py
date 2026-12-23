#!/usr/bin/env python3
"""Statistics of the required per-mora correction for the user's recordings.

For each recording:
  * delta_i = target_i - learner_i  (mean-centred semitones)
  * group morae into VOICED ISLANDS (contiguous morae with a valid contour);
    the conservative abandon unit = whole island, gated by max|delta| in it.
Reports the |delta| distribution and, at several thresholds, how many morae
and how many islands would be abandoned entirely.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402
from probe_mora_seq import text_morae  # noqa: E402
from probe_phrase_features import phrase_fields  # noqa: E402

TEXTS = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                       encoding="utf-8"))


def centre(x):
    x = np.asarray(x, float)
    return x - np.nanmedian(x)


def align_groups(wav, text):
    prep = jp.prepare_learner_audio(wav)
    spans, _ = SR.align(prep, text, SR.CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    return prep, g


def unit_stats(delta, units):
    """units = list of (start, end) mora slices; per-unit max|delta| + sizes."""
    maxs, sizes = [], []
    for (a, b) in units:
        seg = delta[a:b]
        if np.isfinite(seg).any():
            maxs.append(float(np.nanmax(np.abs(seg))))
            sizes.append(int(np.isfinite(seg).sum()))
    return np.array(maxs), np.array(sizes)


def word_units(text):
    m, _ = text_morae(text)
    if m is None:
        return None, None
    units = []
    start = None
    for i, mm in enumerate(m):
        if mm.get("kind") != "mora":
            continue
        if start is None or mm.get("idx_in_word") == 1:
            if start is not None:
                units.append((start, i))
            start = i
    if start is not None:
        units.append((start, len(m)))
    return units, m


def phrase_units(text):
    m, pp = text_morae(text)
    if m is None:
        return None, None
    ph = phrase_fields(text, m, pp)
    if ph is None:
        return None, None
    units = []
    start = None
    for i, p in enumerate(ph):
        if p is None:
            continue
        if p["first"] == 1.0:
            if start is not None:
                units.append((start, i))
            start = i
    if start is not None:
        units.append((start, len(m)))
    return units, m


rows = []

# --- s01-s10: target = 98-speaker native median (harvest) ---
for i in range(1, 11):
    name = f"s{i:02d}.wav"
    utt = f"VOICEACTRESS100_{i:03d}"
    wav = os.path.join(AC, "my_shadowing_16k", name)
    text = TEXTS.get(name)
    if not text:
        continue
    prep, groups = align_groups(wav, text)
    learner = centre(E.robust_contour(wav, groups))
    target = centre(E.native_distribution(utt)["median"])
    if len(target) != len(learner):
        continue
    delta = target - learner
    wu, _ = word_units(text)
    pu, _ = phrase_units(text)
    rows.append({"file": name, "utt": utt, "target": "native_median",
                 "delta": delta, "word_units": wu, "phrase_units": pu})

# --- rec15-17: target = BiGRU prediction ---
for name, text in [("rec15.wav", "見て見てあのさあこの飼い主は"),
                   ("rec16.wav", "見て見て、あのさ、この飼い主は"),
                   ("rec17.wav", "心からの自信が満ちた")]:
    wav = os.path.join(AC, "samples", name[:-4], name)
    prep, groups = align_groups(wav, text)
    learner = centre(E.robust_contour(wav, groups))
    pred = centre(predict_sentence_contour(text))
    if len(pred) != len(learner):
        pred = pred[:len(learner)]
    delta = pred - learner
    wu, _ = word_units(text)
    pu, _ = phrase_units(text)
    rows.append({"file": name, "utt": "", "target": "bigru",
                 "delta": delta, "word_units": wu, "phrase_units": pu})

all_d = np.concatenate([r["delta"][np.isfinite(r["delta"])] for r in rows])
all_w = np.concatenate([unit_stats(r["delta"], r["word_units"])[0]
                        for r in rows if r["word_units"]])
all_p = np.concatenate([unit_stats(r["delta"], r["phrase_units"])[0]
                        for r in rows if r["phrase_units"]])
print("recordings:", len(rows), " morae:", len(all_d),
      " words:", len(all_w), " accent phrases:", len(all_p))
print("\n|delta| (per mora) percentiles (st):")
for p in (50, 75, 90, 95, 99):
    print(f"  p{p:2d} = {np.percentile(all_d, p):.2f}")
print(f"  max = {all_d.max():.2f}")

print("\nper-mora abandon (mora level, for reference):")
for th in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    n = int((np.abs(all_d) > th).sum())
    print(f"  >{th:>3} st : {n:5d} morae ({100*n/len(all_d):4.1f}%)")

def abandon_table(label, maxs, sizes, total_m):
    print(f"\n{label}-level abandon (whole unit kept or whole unit skipped):")
    for th in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        sel = maxs > th
        n_u = int(sel.sum())
        n_m = int(sizes[sel].sum()) if sel.any() else 0
        print(f"  >{th:>3} st : {n_u:4d} units, {n_m:5d} morae ({100*n_m/total_m:4.1f}%)")


abandon_table("WORD", all_w,
              np.concatenate([unit_stats(r["delta"], r["word_units"])[1]
                              for r in rows if r["word_units"]]), len(all_d))
abandon_table("ACCENT PHRASE", all_p,
              np.concatenate([unit_stats(r["delta"], r["phrase_units"])[1]
                              for r in rows if r["phrase_units"]]), len(all_d))

print("\nper recording (accent-phrase level, thresholds 2.0 / 3.0 / 4.0 st):")
for r in rows:
    mx, sz = unit_stats(r["delta"], r["phrase_units"])
    tot_m = int(np.isfinite(r["delta"]).sum())
    print(f"  {r['file']:10} {r['target']:13} {tot_m:3d} morae {len(mx):3d} phrases | "
          + "  ".join(f">%s:{int((mx>t).sum())}ph" % t for t in (2.0, 3.0, 4.0)))
