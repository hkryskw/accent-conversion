#!/usr/bin/env python3
"""Overnight job: build the native sentence standard for ALL JVS parallel sentences.

Why this is safe to run unattended
----------------------------------
  * pure CPU (soundfile + parselmouth); it never touches the GPU, so no training clash
  * fully deterministic: no training, no hyperparameters, no randomness beyond a fixed
    speaker split seed
  * resumable: contours are checkpointed to disk every CHECKPOINT_EVERY sentences, so a
    crash or a reboot loses at most a few minutes
  * non-destructive: writes NEW files (jvs_sentence_std_100.*) and never overwrites the
    existing 10-sentence DB or the threshold that has been validated so far

What it produces
----------------
  dataset/jvs_contours_all100.npz   per (sentence, speaker) per-mora contours
  dataset/jvs_sentence_std_100.npz  per-sentence median contour (the standard)
  dataset/jvs_sentence_std_100.json sentence metadata + calibrated threshold
  OVERNIGHT_REPORT.md               honest numbers, including where the old threshold
                                    would have been wrong
"""
import json
import os
import sys
import time

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

DS = os.path.join(AC, "dataset")
CONT_CACHE = os.path.join(DS, "jvs_contours_all100.npz")
OUT_NPZ = os.path.join(DS, "jvs_sentence_std_100.npz")
OUT_JSON = os.path.join(DS, "jvs_sentence_std_100.json")
REPORT = os.path.join(AC, "OVERNIGHT_REPORT.md")
LOG = os.path.join(AC, "overnight.log")

CHECKPOINT_EVERY = 5
DOWN_ST = 4.0
BUILD_FRAC = 0.8
MIN_SPEAKERS = 20
# N_SENT limits how many sentences to collect, for a smoke test before the real run.
N_SENT = int(os.environ.get("N_SENT", "0"))


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_cache():
    if not os.path.exists(CONT_CACHE):
        return {}
    d = np.load(CONT_CACHE, allow_pickle=True)
    return {tuple(k.split("|")): d[k] for k in d.files}


def save_cache(raw):
    flat = {f"{u}|{s}": v for (u, s), v in raw.items()}
    tmp = CONT_CACHE + ".tmp.npz"
    np.savez_compressed(tmp, **flat)
    os.replace(tmp, CONT_CACHE)


def collect(raw):
    utts = sorted(jp.transcripts())
    if N_SENT:
        utts = utts[:N_SENT]
        log(f"N_SENT={N_SENT} -> smoke test on {len(utts)} sentences")
    done_utts = {u for (u, _) in raw}
    todo = [u for u in utts if u not in done_utts]
    log(f"sentences: {len(utts)} total, {len(done_utts)} cached, {len(todo)} to do")

    spks = jp.speakers()
    log(f"speakers available: {len(spks)}")

    t0 = time.time()
    for i, u in enumerate(todo, 1):
        n = 0
        for s in spks:
            if (u, s) in raw:
                continue
            v = jp.contour_from_jvs(s, u)
            if v is not None:
                raw[(u, s)] = v
                n += 1
        el = time.time() - t0
        eta = el / i * (len(todo) - i)
        log(f"  [{i}/{len(todo)}] {u}: +{n} contours "
            f"(total {len(raw)}), elapsed {el/60:.1f} min, eta {eta/60:.1f} min")
        if i % CHECKPOINT_EVERY == 0:
            save_cache(raw)
            log(f"  checkpoint saved ({len(raw)} contours)")
    save_cache(raw)
    log(f"collection done: {len(raw)} contours")
    return raw


def build_and_calibrate(raw):
    by_utt = {}
    for (u, s), v in raw.items():
        by_utt.setdefault(u, {})[s] = v

    spks = sorted({s for u in by_utt for s in by_utt[u]})
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(spks))
    n_b = int(round(BUILD_FRAC * len(spks)))
    build = {spks[i] for i in perm[:n_b]}
    hold = [spks[i] for i in perm[n_b:]]

    tmpl, meta = {}, {}
    for u, per in by_utt.items():
        counts = [len(v) for v in per.values()]
        modal = max(set(counts), key=counts.count)
        per = {s: v for s, v in per.items() if len(v) == modal}
        if len(per) < MIN_SPEAKERS:
            continue
        norm = {s: v - np.nanmean(v) for s, v in per.items()}
        use = [norm[s] for s in norm if s in build] or list(norm.values())
        med = np.nanmedian(np.array(use), axis=0)
        votes = np.zeros(modal)
        for v in use:
            dd = np.diff(v)
            for k, x in enumerate(dd):
                if x <= -DOWN_ST:
                    votes[k + 1] += 1
        cons = votes >= 0.5 * len(use)
        tmpl[u] = med
        meta[u] = {"morae": modal, "n_speakers": len(per),
                   "downsteps": [int(i) for i in np.where(cons)[0]],
                   "n_build": len(use)}

    # held-out native distribution of r
    rs_all, rs_by_utt = [], {}
    for u, med in tmpl.items():
        vals = []
        for s in hold:
            v = by_utt.get(u, {}).get(s)
            if v is None or len(v) != len(med):
                continue
            a = v - np.nanmean(v)
            ok = np.isfinite(a) & np.isfinite(med)
            if ok.sum() > 5:
                rr = float(np.corrcoef(a[ok], med[ok])[0, 1])
                vals.append(rr)
                rs_all.append(rr)
        if vals:
            rs_by_utt[u] = {"n": len(vals), "mean": float(np.mean(vals)),
                            "p10": float(np.percentile(vals, 10)),
                            "min": float(np.min(vals))}

    rs_all = np.array(rs_all)
    thresholds = {}
    for target_pass in (0.90, 0.925, 0.95):
        thresholds[f"pass_{int(target_pass*100)}"] = float(
            np.percentile(rs_all, 100 * (1 - target_pass)))

    return tmpl, meta, rs_all, rs_by_utt, thresholds, len(build), len(hold)


def main():
    open(LOG, "w", encoding="utf-8").close()
    log("=== overnight template expansion start ===")
    raw = load_cache()
    log(f"cache loaded: {len(raw)} contours")
    raw = collect(raw)
    log("building templates + calibrating ...")
    tmpl, meta, rs_all, rs_by_utt, th, nb, nh = build_and_calibrate(raw)

    np.savez_compressed(OUT_NPZ, **tmpl)
    json.dump({"thresholds": th, "down_st": DOWN_ST,
               "build_speakers": nb, "hold_speakers": nh,
               "sentences": meta},
              open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log(f"wrote {len(tmpl)} templates -> {OUT_NPZ}")

    # ---- report -------------------------------------------------------------
    L = ["# 夜间任务报告：句子标准扩展到全部 JVS parallel", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}", "",
         f"- 成功建模板的句子：**{len(tmpl)}** / {len(set(u for u, _ in raw))}",
         f"- 轮廓样本：**{len(raw)}**",
         f"- 建模板 / 留出说话人：**{nb} / {nh}**（随机划分，seed 0）",
         ""]
    L.append("## 母语者 r 分布（留出说话人）")
    L.append("")
    L.append("| 指标 | 值 |")
    L.append("|---|---|")
    for name, v in (("均值", float(np.mean(rs_all))), ("p5", float(np.percentile(rs_all, 5))),
                    ("p10", float(np.percentile(rs_all, 10))),
                    ("p25", float(np.percentile(rs_all, 25))),
                    ("中位", float(np.median(rs_all))),
                    ("p90", float(np.percentile(rs_all, 90))),
                    ("最小", float(np.min(rs_all)))):
        L.append(f"| {name} | {v:.3f} |")
    L.append("")
    L.append("## 阈值重估（按目标母语通过率反推）")
    L.append("")
    L.append("| 目标母语通过率 | 需要的阈值 |")
    L.append("|---|---|")
    for k, v in th.items():
        L.append(f"| {k.replace('pass_', '')}% | **{v:.3f}** |")
    L.append("")
    old = 0.870
    actual = float((rs_all >= old).mean())
    L.append(f"> 旧阈值 **0.870** 在 100 句样本上的母语通过率 = **{actual*100:.1f}%**")
    L.append("")
    L.append("## 最难的 10 句（母语 p10 最低）")
    L.append("")
    L.append("| 句子 | 拍数 | 母语均值 | 母语 p10 |")
    L.append("|---|---|---|---|")
    worst = sorted(rs_by_utt.items(), key=lambda kv: kv[1]["p10"])[:10]
    for u, st in worst:
        L.append(f"| {u} | {meta[u]['morae']} | {st['mean']:.3f} | {st['p10']:.3f} |")
    L.append("")
    L.append("## 早上要做的事")
    L.append("")
    L.append("1. 听 `samples/take3_identity_roundtrip.wav` vs `samples/take3_fix_v2.wav`，")
    L.append("   决定 WORLD 重合成本身干不干净。")
    L.append("2. 决定是否把 `sentence_standard.py` 切到新模板库：")
    L.append("   `DB_NPZ`/`DB_JSON` 指向 `jvs_sentence_std_100.*`，并用上表新阈值。")
    L.append("3. 若换阈值，需要重跑一次留出集验证（脚本已含）。")
    open(REPORT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    log(f"report -> {REPORT}")
    log("=== done ===")


if __name__ == "__main__":
    main()
