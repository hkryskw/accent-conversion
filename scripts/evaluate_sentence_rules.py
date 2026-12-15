#!/usr/bin/env python3
"""Which rule should judge a sentence? Compare candidate metrics honestly.

Triggered by a negative self-test result: the global-correlation rule catches a
"flattened" contour 5/5, but a single downstep shifted 2 morae early only 1/5 -- one local
edit barely moves a whole-sentence correlation. My earlier 3-sentence sensitivity check
happened to pick cases where it did move, so that claim was overstated.

This script evaluates several rules on the SAME held-out natives and the SAME corrupted
variants, so the trade-off (native false positives vs error detection) is visible.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

# Keep the cache on the project drive: /tmp is wiped when the WSL VM idles out, which
# silently turned every "cheap rerun" into a full re-extraction.
CACHE = os.path.join(AC, "dataset", "jvs_contours_cache.npz")
DOWN_ST = 4.0
MORAFINAL = {"a", "i", "u", "e", "o", "I", "U", "N", "cl"}
N_UTT = 10


def load():
    if not os.path.exists(CACHE):
        print(f"cache missing, collecting {N_UTT} sentences from JVS ...")
        tr = sorted(jp.transcripts())
        raw = {}
        for u in tr[:N_UTT]:
            for s in jp.speakers():
                v = jp.contour_from_jvs(s, u)
                if v is not None:
                    raw.setdefault(u, {})[s] = v
            print(f"  {u}: {len(raw.get(u, {}))} speakers", flush=True)
        flat = {f"{u}|{s}": v for u, per in raw.items() for s, v in per.items()}
        np.savez_compressed(CACHE, **flat)
        print(f"cached -> {CACHE}")
        return raw
    d = np.load(CACHE, allow_pickle=True)
    raw = {}
    for k, v in d.items():
        u, s = k.split("|")
        raw.setdefault(u, {})[s] = v
    print(f"loaded {sum(len(v) for v in raw.values())} contours from {CACHE}")
    return raw


def norm(v):
    return v - np.nanmean(v)


def downsteps(v, thr=DOWN_ST):
    dd = np.diff(v)
    return [k + 1 for k, x in enumerate(dd) if x <= -thr]


def feats(v, tmpl, cons):
    ok = np.isfinite(v) & np.isfinite(tmpl)
    r = float(np.corrcoef(v[ok], tmpl[ok])[0, 1]) if ok.sum() >= 5 else np.nan
    obs = downsteps(v)
    if cons:
        hit = sum(1 for p in cons if any(abs(g - p) <= 1 for g in obs))
        recall = hit / len(cons)
    else:
        recall = np.nan
    # local fidelity: at each consensus downstep, how big is the learner's fall there?
    d = np.diff(v)
    fid = []
    for p in cons:
        # best fall within +/-1 mora
        cand = [d[p - 1 + o] for o in (-1, 0, 1) if 0 <= p - 1 + o < len(d)]
        fid.append(min(cand) if cand else 0.0)
    fid_mean = float(np.mean(fid)) if fid else np.nan
    return {"r": r, "recall": recall, "fall_at_consensus_st": fid_mean,
            "n_extra_falls": max(0, len(obs) - (len(cons) if cons else 0))}


def corrupt(v, mode):
    d = np.diff(v)
    k = int(np.argmin(d))
    if mode == "shift2":
        w = v.copy()
        lo, hi = max(k - 1, 0), min(k + 3, len(v))
        w[lo:hi] = np.roll(v[lo:hi], 2)
        return w
    if mode == "shift1":
        w = v.copy()
        lo, hi = max(k - 1, 0), min(k + 3, len(v))
        w[lo:hi] = np.roll(v[lo:hi], 1)
        return w
    if mode == "flatten":
        return np.maximum.accumulate(v)
    return v


def main():
    raw = load()
    utts = sorted(raw)
    spks = sorted({s for u in utts for s in raw[u]})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(spks))
    n_b = int(round(0.8 * len(spks)))
    build = {spks[i] for i in perm[:n_b]}
    hold = [spks[i] for i in perm[n_b:]]

    # per-sentence template + consensus from BUILD only
    T, CONS = {}, {}
    for u in utts:
        per = {s: v for s, v in raw[u].items() if len(v) == max(
            set(len(x) for x in raw[u].values()), key=[len(x) for x in raw[u].values()].count)}
        use = [norm(v) for s, v in per.items() if s in build]
        if len(use) < 10:
            continue
        T[u] = np.nanmedian(np.array(use), axis=0)
        votes = np.zeros(len(T[u]))
        for v in use:
            for p in downsteps(v):
                votes[p] += 1
        CONS[u] = [int(i) for i in np.where(votes >= 0.5 * len(use))[0]]

    print(f"sentences {len(T)}  build speakers {len(build)}  held-out {len(hold)}\n")

    NAT, COR = [], []
    for u in T:
        for s in hold:
            v = raw[u].get(s)
            if v is None or len(v) != len(T[u]):
                continue
            base = norm(v)
            NAT.append(feats(base, T[u], CONS[u]))
            for mode in ("shift1", "shift2", "flatten"):
                COR.append((mode, feats(corrupt(base, mode), T[u], CONS[u])))

    r_nat = np.array([f["r"] for f in NAT])
    rec_nat = np.array([f["recall"] for f in NAT])
    fid_nat = np.array([f["fall_at_consensus_st"] for f in NAT])
    print(f"held-out native samples: {len(NAT)}")
    print(f"  r        : mean {np.nanmean(r_nat):.3f}  p10 {np.nanpercentile(r_nat,10):.3f}")
    print(f"  recall   : mean {np.nanmean(rec_nat):.3f}  p10 {np.nanpercentile(rec_nat,10):.3f}")
    print(f"  fall@s   : mean {np.nanmean(fid_nat):.2f} st  p10 {np.nanpercentile(fid_nat,10):.2f}")

    def rate(rows, key, pred):
        vals = [f for f in rows if pred(f)]
        return len(vals)

    rules = {
        "r >= 0.87": lambda f: f["r"] >= 0.87,
        "r >= 0.80": lambda f: f["r"] >= 0.80,
        "recall >= 0.5": lambda f: f["recall"] >= 0.5,
        "recall >= 0.7": lambda f: f["recall"] >= 0.7,
        "fall@s <= -2.0": lambda f: f["fall_at_consensus_st"] <= -2.0,
        "r>=0.87 AND recall>=0.5": lambda f: f["r"] >= 0.87 and f["recall"] >= 0.5,
        "r>=0.80 AND fall@s<=-2.0": lambda f: f["r"] >= 0.80 and f["fall_at_consensus_st"] <= -2.0,
    }

    print(f"\n{'rule':28} {'native pass':>12} {'catch shift1':>13} "
          f"{'catch shift2':>13} {'catch flat':>11}")
    for name, pred in rules.items():
        nat_pass = rate(NAT, "r", pred) / len(NAT)
        c1 = sum(1 for m, f in COR if m == "shift1" and not pred(f))
        c2 = sum(1 for m, f in COR if m == "shift2" and not pred(f))
        cf = sum(1 for m, f in COR if m == "flatten" and not pred(f))
        n1 = sum(1 for m, _ in COR if m == "shift1")
        n2 = sum(1 for m, _ in COR if m == "shift2")
        nf = sum(1 for m, _ in COR if m == "flatten")
        print(f"{name:28} {nat_pass*100:11.1f}% {c1/n1*100:12.1f}% "
              f"{c2/n2*100:12.1f}% {cf/nf*100:10.1f}%")

    print("\nNote: 'native pass' too low = unfair to natives; 'catch' too low = useless.")
    print("A usable rule needs both high.")


if __name__ == "__main__":
    main()
