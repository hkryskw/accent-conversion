#!/usr/bin/env python3
"""Native fairness of the tier-3 (BiGRU) standard on ARBITRARY sentences.

Threshold 0.820 was set from p10 = 0.823 of the held-out contour correlations. That number
came from comparing the PREDICTED contour against the native MEDIAN template of the same
sentence. Here the question is the production one: take a real native recording of a
sentence that is NOT in the 100-sentence library, run the normal tier-3 path, and see
whether the native passes.

If natives fail often, the threshold is wrong for real use no matter how good p10 looked.
nonpara30 is ideal for this: every speaker recorded different texts, so none of these
sentences can be in the template library, and the audio is genuine native speech.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from sentence_standard import (SEQ_THRESHOLD, judge, load_db,  # noqa: E402
                               resolve_reference)

N_SPK = 3
N_UTT = 8

tmpl, meta = load_db()
spks = jp.speakers()[:N_SPK]
rows = []
for spk in spks:
    tdir = os.path.join(jp.JVS, spk, "nonpara30")
    tx = os.path.join(tdir, "transcripts_utf8.txt")
    if not os.path.exists(tx):
        print(f"  skip {spk}: no transcripts")
        continue
    texts = {}
    with open(tx, encoding="utf-8") as f:
        for ln in f:
            if ":" in ln:
                k, v = ln.split(":", 1)
                texts[k.strip()] = v.strip()
    names = sorted(texts)[:N_UTT]
    for name in names:
        # JVS ships 24 kHz 16-bit takes under wav24kHz16bit, not wav/
        wav = os.path.join(tdir, "wav24kHz16bit", f"{name}.wav")
        if not os.path.exists(wav):
            print(f"  {spk}/{name}: wav missing ({wav})")
            continue
        text = texts[name]
        ref = resolve_reference(None, text, tmpl, meta)
        if ref is None or ref["kind"] != "seq":
            print(f"  {spk}/{name}: routed to {ref['kind'] if ref else None}")
            continue
        try:
            prep = jp.prepare_learner_audio(wav)
            v, score = jp.contour_from_audio(prep, text)
        except Exception as e:  # noqa: BLE001
            print(f"  {spk}/{name}: align failed {type(e).__name__}")
            continue
        if v is None or len(v) != len(ref["contour"]):
            print(f"  {spk}/{name}: mora mismatch "
                  f"{None if v is None else len(v)} vs {len(ref['contour'])}")
            continue
        res = judge(v, ref["contour"], ref["cons"], ref["threshold"])
        rows.append({"spk": spk, "utt": name, "morae": len(v),
                     "r": round(float(res["r"]), 3),
                     "ok": bool(res["ok"]),
                     "text": text[:26]})

print(f"\n=== 母语者 / 任意句子（nonpara30）tier 3 判定，阈值 {SEQ_THRESHOLD} ===")
print(f"  {'spk':8} {'utt':16} {'morae':>6} {'r':>7}  verdict")
for r in rows:
    print(f"  {r['spk']:8} {r['utt']:16} {r['morae']:6d} {r['r']:+7.3f}  "
          f"{'PASS' if r['ok'] else 'fail'}")

if rows:
    rs = np.array([r["r"] for r in rows])
    npass = sum(1 for r in rows if r["ok"])
    print(f"\n  n = {len(rows)}")
    print(f"  mean r = {rs.mean():.3f}   p10 = {np.percentile(rs,10):.3f}   "
          f"min = {rs.min():.3f}")
    print(f"  母语通过率 = {npass}/{len(rows)} = {npass/len(rows)*100:.1f}%")
    print(f"  通过在 {SEQ_THRESHOLD} 的比例: {npass/len(rows)*100:.1f}% "
          f"({'>=> 90%' if npass/len(rows) >= 0.9 else '< 90%，阈值偏低'})")
    json.dump({"n": len(rows), "mean_r": float(rs.mean()),
               "p10": float(np.percentile(rs, 10)),
               "pass_rate": npass / len(rows), "threshold": SEQ_THRESHOLD,
               "detail": rows},
              open(os.path.join(AC, "dataset", "seq_native_fairness.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
