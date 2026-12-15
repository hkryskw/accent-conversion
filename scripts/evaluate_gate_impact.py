#!/usr/bin/env python3
"""Measure what the outlier gate changes, on natives and on degraded input.

Checkpoints requested:
  A. native pass rate on the 80/20 held-out split must stay >= 90% after gating
  B. the gate must not delete genuine accent peaks (count gated native morae)
  C. the reverb case must reproduce r ~= 0.856 through the wired-up judge
  D. report the re-calibrated thresholds for 90 / 92.5 / 95% native pass
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from sentence_standard import judge  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_all100.npz")
TDB = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
META = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
ROB = os.path.join(AC, "dataset", "robustness")


def load_all():
    d = np.load(CACHE, allow_pickle=True)
    raw = {}
    for k in d.files:
        u, s = k.split("|")
        raw.setdefault(u, {})[s] = d[k]
    return raw


def main():
    raw = load_all()
    tdb = np.load(TDB, allow_pickle=True)
    meta = json.load(open(META, encoding="utf-8"))
    spks = sorted({s for u in raw for s in raw[u]})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(spks))
    n_b = int(round(0.8 * len(spks)))
    hold = [spks[i] for i in perm[n_b:]]

    rows = []
    gated_morae = 0
    total_morae = 0
    for u in tdb.files:
        tmpl = tdb[u]
        cons = meta["sentences"][u]["downsteps"]
        for s in hold:
            v = raw.get(u, {}).get(s)
            if v is None or len(v) != len(tmpl):
                continue
            r_g = judge(v, tmpl, cons, 0.0)                    # gate on
            r_0 = judge(v, tmpl, cons, 0.0, use_gate=False)    # gate off
            if r_g.get("r") is None or r_0.get("r") is None:
                continue
            rows.append({"utt": u, "spk": s,
                         "r_gated": r_g["r"], "r_raw": r_0["r"],
                         "delta_r": r_g.get("delta_r", np.nan),
                         "n_out": r_g.get("n_outliers", 0),
                         "n_tot": r_g.get("n_total", len(v))})
            gated_morae += r_g.get("n_outliers", 0)
            total_morae += r_g.get("n_total", len(v))

    n = len(rows)
    print(f"留出母语样本: {n}\n")

    def stats(key):
        a = np.array([r[key] for r in rows], dtype=float)
        a = a[np.isfinite(a)]
        return a

    print("=" * 78)
    print("A. 门控前后母语 r 分布")
    print("=" * 78)
    print(f"{'metric':12} {'mean':>7} {'p5':>7} {'p10':>7} {'median':>7} {'min':>7}")
    for name, key in (("未门控 r", "r_raw"), ("门控后 r", "r_gated"), ("差分 ΔF0", "delta_r")):
        a = stats(key)
        print(f"{name:12} {a.mean():7.3f} {np.percentile(a,5):7.3f} "
              f"{np.percentile(a,10):7.3f} {np.median(a):7.3f} {a.min():7.3f}")

    print()
    print("=" * 78)
    print("A2. 各阈值下母语通过率（门控后）")
    print("=" * 78)
    a = stats("r_gated")
    for t in (0.80, 0.838, 0.87, 0.90, 0.92):
        print(f"  阈值 {t:.3f} -> 通过率 {(a >= t).mean()*100:5.1f}%")
    print("  反推阈值：")
    for target in (0.90, 0.925, 0.95):
        print(f"    母语通过 {target*100:.1f}% 需阈值 "
              f"{np.percentile(a, 100*(1-target)):.3f}")

    print()
    print("=" * 78)
    print("B. 门控是否误杀正常重音核")
    print("=" * 78)
    outs = np.array([r["n_out"] for r in rows])
    tots = np.array([r["n_tot"] for r in rows])
    print(f"  被判离群的母语拍总数: {gated_morae} / {total_morae} "
          f"({gated_morae/max(total_morae,1)*100:.2f}%)")
    print(f"  每句被剔除的拍数: mean {outs.mean():.2f}  max {outs.max()}  "
          f"有剔除的句子占比 {(outs>0).mean()*100:.1f}%")
    heavy = [r for r in rows if r["n_out"] / max(r["n_tot"], 1) > 0.20]
    print(f"  触发 >20% 拒判的母语样本: {len(heavy)} / {n}")

    # ---- C. reverb reproduces? ----
    print()
    print("=" * 78)
    print("C. 退化集复验（dataset/robustness/）")
    print("=" * 78)
    utt = "VOICEACTRESS100_003"
    tmpl = tdb[utt]
    cons = meta["sentences"][utt]["downsteps"]
    TEXT = jp.transcripts()[utt]
    print(f"{'file':22} {'r(门控)':>12} {'r(未门控)':>12} {'ΔF0':>8} {'离群':>10} {'拒判':>6}")
    for fn in ("clean.wav", "reverb.wav", "hp180.wav", "bandlimit.wav", "snr10.wav"):
        p = os.path.join(ROB, fn)
        if not os.path.exists(p):
            continue
        prep = jp.prepare_learner_audio(p)
        v, _ = jp.contour_from_audio(prep, TEXT)
        if v is None or len(v) != len(tmpl):
            print(f"{fn:22} n!=template")
            continue
        g = judge(v, tmpl, cons, 0.0)
        r0 = judge(v, tmpl, cons, 0.0, use_gate=False)
        dr = g.get("delta_r", float("nan"))
        print(f"{fn:22} {g.get('r', float('nan')):12.3f} "
              f"{r0.get('r', float('nan')):12.3f} {dr:8.3f} "
              f"{str(g.get('n_outliers')) + '/' + str(g.get('n_total')):>10} "
              f"{'是' if g.get('ok') is None else '否':>6}")

    print()
    print("=" * 78)
    print("D. 建议")
    print("=" * 78)
    print("  · 若门控后 p10 >= 0.838 且误杀率 < 2%，则保留门控并按上表重设阈值")
    print("  · 高通/带限样本若仍低于阈值，属已知不可救情形，应走 prepare_learner_audio")
    print("    的低频能量比告警而不是强行打分")


if __name__ == "__main__":
    main()
