#!/usr/bin/env python3
"""Validate Route A: rule-generated AP skeleton vs the 100 native median contours.

Success criterion (user's): mean r >= 0.85 against dataset/jvs_sentence_std_100.npz,
which would let the skeleton replace the static template library and unlock arbitrary
sentences.

Also grid-searches the three physical parameters (downstep depth, declination slope,
catathesis) so the reported number is the best the rule family can do, not a lucky guess.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from ap_skeleton import ap_skeleton, mora_kana  # noqa: E402

DS = os.path.join(AC, "dataset")
TDB = os.path.join(DS, "jvs_sentence_std_100.npz")
META = os.path.join(DS, "jvs_sentence_std_100.json")


def load():
    import jvs_prosody as jp
    tdb = np.load(TDB, allow_pickle=True)
    tr = jp.transcripts()
    items, mismatch = [], []
    for u in tdb.files:
        text = tr.get(u)
        if not text:
            continue
        tmpl = tdb[u]
        kana = mora_kana(text)
        if len(kana) != len(tmpl):
            mismatch.append((u, len(kana), len(tmpl)))
            continue
        items.append((u, text, tmpl))
    return items, mismatch


def score(items, **kw):
    rs = []
    for u, text, tmpl in items:
        sk = ap_skeleton(text, **kw)
        if len(sk) != len(tmpl):
            continue
        ok = np.isfinite(tmpl) & np.isfinite(sk)
        if ok.sum() < 5:
            continue
        rs.append(float(np.corrcoef(sk[ok], tmpl[ok])[0, 1]))
    return np.array(rs)


def main():
    items, mismatch = load()
    print(f"可用句子 {len(items)}；拍数不一致被跳过 {len(mismatch)}")
    if mismatch[:8]:
        print("  例（句子, 规则拍数, 模板拍数）:")
        for u, a, b in mismatch[:8]:
            print(f"    {u}  {a} vs {b}")

    base = score(items, down_step=3.5, decl_per_mora=0.08, catathesis=1.0)
    print("\n" + "=" * 70)
    print("默认参数 (down 3.5 st, decl 0.08 st/拍, catathesis 1.0 st)")
    print("=" * 70)
    print(f"  n={len(base)}  mean r = {base.mean():.3f}  "
          f"p10 = {np.percentile(base,10):.3f}  min = {base.min():.3f}  "
          f"max = {base.max():.3f}")
    print(f"  r >= 0.85 的句子占比: {(base >= 0.85).mean()*100:.1f}%")

    print("\n" + "=" * 70)
    print("参数网格搜索（最大化 mean r）")
    print("=" * 70)
    best = None
    for down in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        for decl in (0.0, 0.04, 0.08, 0.12, 0.16):
            for cata in (0.0, 0.5, 1.0, 1.5, 2.0):
                r = score(items, down_step=down, decl_per_mora=decl, catathesis=cata)
                m = float(r.mean())
                if best is None or m > best[0]:
                    best = (m, down, decl, cata, r)
    m, down, decl, cata, r = best
    print(f"  最优: down={down} st, decl={decl} st/拍, catathesis={cata} st")
    print(f"  mean r = {m:.3f}   p10 = {np.percentile(r,10):.3f}   min = {r.min():.3f}")
    print(f"  r >= 0.85 的句子占比: {(r >= 0.85).mean()*100:.1f}%")
    print(f"  达标（>=0.85）: {'是' if m >= 0.85 else '否'}")

    # 桥/箸 方向正确性（符号规则的强项）
    print("\n" + "=" * 78)
    print("最小对立体方向检查（骨架应当 100% 正确）")
    print("=" * 78)
    for w in ("橋", "箸", "雨", "飴", "こころ", "たまご"):
        sk = ap_skeleton(w, down_step=down, decl_per_mora=decl, catathesis=cata)
        kana = mora_kana(w)
        print(f"  {w:6} morae={kana}  skeleton=" +
              " ".join(f"{x:+.2f}" for x in sk))


if __name__ == "__main__":
    main()
