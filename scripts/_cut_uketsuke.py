#!/usr/bin/env python3
"""Cut the うけつけ region out of each version for Praat inspection."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from ap_skeleton import mora_kana  # noqa: E402

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
full = "".join(PARTS)
kana = mora_kana(full)
prep = jp.prepare_learner_audio("samples/long1/long13.wav")
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])

# find ウ ケ ツ ケ
target = ["ウ", "ケ", "ツ", "ケ"]
hits = []
for i in range(len(kana) - 3):
    if kana[i:i + 4] == target:
        hits.append(i)
print("kana 序列中与 ウケツケ 匹配的位置（拍索引，0-based）:", hits)
print("总拍数 kana / groups:", len(kana), len(groups))

for h in hits[:2]:
    a = groups[h][0][0]
    b = groups[min(h + 3, len(groups) - 1)][-1][1]
    pad = 0.25
    a, b = max(0.0, a - pad), b + pad
    print(f"\n  受付 region: {a:.2f}-{b:.2f}s")
    os.makedirs(os.path.join(AC, "samples/long1/excerpt"), exist_ok=True)
    for tag, p in (("before", "samples/long1/long13.wav"),
                   ("v2_full", "samples/long1/long13_v2.wav"),
                   ("v3_strength06", "samples/long1/long13_v3.wav")):
        y, sr = sf.read(os.path.join(AC, p), dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        seg = y[int(a * sr):int(b * sr)]
        dst = os.path.join(AC, "samples/long1/excerpt", f"uketsuke_{tag}.wav")
        sf.write(dst, (seg / max(np.abs(seg).max(), 1e-9) * 0.9).astype("float32"), sr)
        print(f"    {tag:14} -> {os.path.basename(dst)}")
    break
