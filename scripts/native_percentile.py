#!/usr/bin/env python3
"""Map a correlation score to "how does this compare to native speakers".

The 0.870 threshold was set so ~92.5% of held-out NATIVES pass. That is the right bar for
"don't blame native speech", but it is a brutal bar for a learner, and a bare ❌ says
nothing about improvement. So compute the native distribution of r (80/20 speaker split,
threshold never sees the held-out speakers) and report a percentile instead.

Also prints the r for every take on disk so progress is legible.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_cache.npz")
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
UTT = "VOICEACTRESS100_003"


def load_native_dist():
    d = np.load(CACHE, allow_pickle=True)
    raw = {}
    for k, v in d.items():
        u, s = k.split("|")
        raw.setdefault(u, {})[s] = v
    spks = sorted({s for u in raw for s in raw[u]})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(spks))
    n_b = int(round(0.8 * len(spks)))
    build = {spks[i] for i in perm[:n_b]}
    hold = [spks[i] for i in perm[n_b:]]

    T = {}
    for u in raw:
        counts = [len(v) for v in raw[u].values()]
        modal = max(set(counts), key=counts.count)
        per = {s: v for s, v in raw[u].items() if len(v) == modal}
        use = [v - np.nanmean(v) for s, v in per.items() if s in build]
        T[u] = np.nanmedian(np.array(use), axis=0)

    rs = []
    for u in raw:
        for s in hold:
            v = raw[u].get(s)
            if v is None or len(v) != len(T[u]):
                continue
            a = v - np.nanmean(v)
            ok = np.isfinite(a) & np.isfinite(T[u])
            if ok.sum() > 5:
                rs.append(float(np.corrcoef(a[ok], T[u][ok])[0, 1]))
    return np.array(rs)


def native_percentile(r, dist):
    return float((dist < r).mean() * 100.0)


def take_r(path, text):
    p = jp.prepare_learner_audio(path)
    spans, score = align(p, text, CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    v = jp.mora_f0_st(p, g)
    tmpl = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"),
                   allow_pickle=True)[UTT]
    if len(v) != len(tmpl):
        return float("nan")
    a = v - np.nanmean(v)
    ok = np.isfinite(a) & np.isfinite(tmpl)
    return float(np.corrcoef(a[ok], tmpl[ok])[0, 1])


dist = load_native_dist()
print(f"原生 r 分布（留出说话人，n={len(dist)}）:")
for q in (5, 10, 25, 50, 75, 90, 95):
    print(f"  p{q:<2} = {np.percentile(dist, q):.3f}")
print(f"  min = {dist.min():.3f}  max = {dist.max():.3f}")
print(f"  阈值 0.870 -> 原生通过率 {(dist >= 0.870).mean()*100:.1f}%\n")

text = jp.transcripts()[UTT]
D = os.path.join(AC, "samples")
print(f"{'take':46} {'r':>7} {'母语百分位':>11}")
for fn in sorted(os.listdir(D)):
    if not fn.startswith(UTT) or not fn.endswith(".wav"):
        continue
    r = take_r(os.path.join(D, fn), text)
    if not np.isfinite(r):
        continue
    print(f"{fn:46} {r:+7.3f} {native_percentile(r, dist):10.1f}%")
