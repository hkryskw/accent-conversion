#!/usr/bin/env python3
"""Calibrate a sentence-level pitch standard from JVS parallel, and test it honestly.

Protocol (no training, no GPU):
  * 10 shared sentences x 100 professional speakers
  * per mora, median F0 from JVS's own lab/mon alignment (no aligner needed)
  * remove each speaker's own constant pitch offset (NOT a linear trend: a downstep is
    a local trend change, removing it would erase the very thing we judge)
  * BUILD 80 speakers -> template = per-mora median contour + consensus downsteps
  * threshold taken from the BUILD distribution (10th percentile of shape correlation)
  * HELD-OUT 20 speakers -> pass rate is measured on speakers the threshold never saw
  * sensitivity check: deliberately corrupt a contour (shift / remove downsteps) and
    confirm the metric reacts. A criterion that cannot fail is not a criterion.

A pass rate near 90% on held-out natives means the standard does not blame native speech.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
N_UTT = int(os.environ.get("N_UTT", "10"))
CACHE = f"/tmp/jvs_contours_{N_UTT}.npz"
BUILD_FRAC = 0.8
DOWN_ST = 4.0          # a >=4 st adjacent fall counts as a downstep event
MORAFINAL = {"a", "i", "u", "e", "o", "I", "U", "N", "cl"}


def read_mon(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            p = ln.split()
            if len(p) < 3:
                continue
            if "." in p[0]:
                a, b = float(p[0]), float(p[1])
            else:
                a, b = int(p[0]) / 1e7, int(p[1]) / 1e7
            rows.append((a, b, p[2]))
    return rows


def mora_groups(rows):
    groups, cur = [], []
    for a, b, ph in rows:
        if ph in ("sil", "pau", "sp"):
            continue
        cur.append((a, b, ph))
        if ph in MORAFINAL:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def mora_st(wav, groups):
    import parselmouth
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=60, pitch_ceiling=600, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    out = []
    for g in groups:
        a, b = g[0][0], g[-1][1]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        out.append(12 * np.log2(float(np.median(f0[m])) / 100.0) if m.sum() >= 2 else np.nan)
    return np.array(out)


def speakers():
    return sorted(d for d in os.listdir(JVS) if d.startswith("jvs")
                  and os.path.isdir(os.path.join(JVS, d)))


def utt_ids(n):
    tr = os.path.join(JVS, "jvs001", "parallel100", "transcripts_utf8.txt")
    ids = []
    with open(tr, encoding="utf-8") as f:
        for ln in f:
            if ":" in ln:
                ids.append(ln.split(":", 1)[0].strip())
    return sorted(ids)[:n]


def collect():
    """{(utt, spk): contour} cached to disk so reruns are cheap."""
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        return {tuple(k.split("|")): v for k, v in d.items()}
    spk_all, utts = speakers(), utt_ids(N_UTT)
    out, done = {}, 0
    for u in utts:
        for s in spk_all:
            wav = os.path.join(JVS, s, "parallel100", "wav24kHz16bit", f"{u}.wav")
            lab = os.path.join(JVS, s, "parallel100", "lab", "mon", f"{u}.lab")
            if not (os.path.exists(wav) and os.path.exists(lab)):
                continue
            try:
                g = mora_groups(read_mon(lab))
                if len(g) < 3:
                    continue
                v = mora_st(wav, g)
            except Exception:
                continue
            if np.isnan(v).mean() > 0.4:
                continue
            out[f"{u}|{s}"] = v
            done += 1
        print(f"  collected {u}: {done} total", flush=True)
    np.savez_compressed(CACHE, **out)
    return {tuple(k.split("|")): v for k, v in out.items()}


def main():
    print("collecting JVS parallel contours (cached to /tmp) ...")
    C = collect()
    utts = sorted({u for u, _ in C})
    spks = sorted({s for _, s in C})
    print(f"contours: {len(C)}  sentences: {len(utts)}  speakers: {len(spks)}")

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(spks))
    n_build = int(round(BUILD_FRAC * len(spks)))
    build = [spks[i] for i in perm[:n_build]]
    hold = [spks[i] for i in perm[n_build:]]
    bset, hset = set(build), set(hold)
    print(f"build {len(build)} speakers / held-out {len(hold)}")

    build_rs, hold_rs = [], []
    hold_rows = []
    consensus_info = []

    for u in utts:
        # only speakers whose mora count is the modal one -- JVS labels vary slightly
        per = {s: C[(u, s)] for s in spks if (u, s) in C}
        if len(per) < 20:
            continue
        counts = [len(v) for v in per.values()]
        modal = max(set(counts), key=counts.count)
        per = {s: v for s, v in per.items() if len(v) == modal}
        if len(per) < 20:
            continue

        # offset removal per speaker
        norm = {s: (v - np.nanmean(v)) for s, v in per.items()}
        bm = np.nanmedian(np.array([norm[s] for s in norm if s in bset]), axis=0)

        cons = np.zeros(modal, dtype=bool)
        for s in norm:
            if s not in bset:
                continue
            d = np.diff(norm[s])
            for k, val in enumerate(d):
                if val <= -DOWN_ST:
                    cons[k + 1] = True
        # keep only positions a majority of build speakers agree on
        votes = np.zeros(modal)
        nb = 0
        for s in norm:
            if s not in bset:
                continue
            nb += 1
            d = np.diff(norm[s])
            for k, val in enumerate(d):
                if val <= -DOWN_ST:
                    votes[k + 1] += 1
        cons = (votes >= 0.5 * max(nb, 1)) if nb else cons
        consensus_info.append((u, modal, [int(i) for i in np.where(cons)[0]]))

        for s, v in norm.items():
            ok = np.isfinite(v) & np.isfinite(bm)
            if ok.sum() < 5:
                continue
            r = float(np.corrcoef(v[ok], bm[ok])[0, 1])
            if s in bset:
                build_rs.append(r)
            else:
                hold_rs.append(r)
                # downstep recall against consensus positions (allow +/-1 mora)
                got = []
                d = np.diff(v)
                for k, val in enumerate(d):
                    if val <= -DOWN_ST:
                        got.append(k + 1)
                rec_hit = 0
                for p in np.where(cons)[0]:
                    if any(abs(g - p) <= 1 for g in got):
                        rec_hit += 1
                need = int(cons.sum())
                recall = rec_hit / need if need else 1.0
                hold_rows.append({"utt": u, "spk": s, "r": r, "recall": recall,
                                  "need": need, "got": len(got)})

    build_rs = np.array(build_rs)
    hold_rs = np.array(hold_rs)
    thr = float(np.percentile(build_rs, 10))     # 90% of BUILD speakers pass by design
    print("\n=== consensus downsteps per sentence (>=50% of build speakers) ===")
    for u, m, pos in consensus_info:
        print(f"  {u}  {m:2d} morae  downsteps after mora {pos}")

    print("\n=== shape correlation r (native vs template) ===")
    print(f"  build : mean {build_rs.mean():.3f}  p10 {np.percentile(build_rs,10):.3f}  "
          f"min {build_rs.min():.3f}   (n={len(build_rs)})")
    print(f"  held  : mean {hold_rs.mean():.3f}  p10 {np.percentile(hold_rs,10):.3f}  "
          f"min {hold_rs.min():.3f}   (n={len(hold_rs)})")

    print(f"\n=== threshold calibrated on BUILD (10th pct) = r >= {thr:.3f} ===")
    pass_b = float((build_rs >= thr).mean())
    pass_h = float((hold_rs >= thr).mean())
    print(f"  build pass rate  : {pass_b*100:.1f}%")
    print(f"  HELD-OUT pass    : {pass_h*100:.1f}%   <- the honest number")

    # combined rule: shape correlation AND downstep recall
    print("\n=== combined rule: r >= thr AND downstep recall >= 0.5 ===")
    for r_thr in (thr - 0.05, thr, thr + 0.05):
        sel = [row for row in hold_rows if row["r"] >= r_thr and row["recall"] >= 0.5]
        print(f"  r >= {r_thr:.3f}: held-out pass {len(sel)/len(hold_rows)*100:5.1f}%")

    # ---- sensitivity: can the metric detect a wrong contour? ----------------------
    print("\n=== sensitivity check (must fail these) ===")
    for u in utts[:3]:
        per = {s: C[(u, s)] for s in spks if (u, s) in C}
        counts = [len(v) for v in per.values()]
        modal = max(set(counts), key=counts.count)
        per = {s: v for s, v in per.items() if len(v) == modal}
        if not per:
            continue
        norm = {s: (v - np.nanmean(v)) for s, v in per.items()}
        bm = np.nanmedian(np.array([norm[s] for s in norm if s in bset]), axis=0)
        s0 = next(iter(norm))
        v = norm[s0].copy()
        r_orig = float(np.corrcoef(v, bm)[0, 1])

        # (a) shift the biggest downstep 2 morae earlier (a real placement error)
        d = np.diff(v)
        k = int(np.argmin(d))
        v_shift = v.copy()
        seg = v_shift[k - 1:k + 3]
        v_shift[k - 1:k + 3] = np.roll(seg, 2)
        r_shift = float(np.corrcoef(v_shift, bm)[0, 1])

        # (b) flatten all downsteps (heiban-ised: keep rising, no falls)
        v_flat = np.maximum.accumulate(v)
        r_flat = float(np.corrcoef(v_flat, bm)[0, 1])

        print(f"  {u}: original r={r_orig:.3f} | downstep shifted r={r_shift:.3f} | "
              f"flattened r={r_flat:.3f}   (thr {thr:.3f})")

    print("\nsummary JSON:")
    print(json.dumps({"threshold": thr, "build_pass": pass_b, "holdout_pass": pass_h,
                      "n_build_spk": len(build), "n_hold_spk": len(hold),
                      "n_utts": len(utts)}, indent=2))


if __name__ == "__main__":
    main()
