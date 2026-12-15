#!/usr/bin/env python3
"""CER of the synthesised samples against their references."""
import re
import unicodedata

import jiwer

PAIRS = [
    ("s01_bypass", "また、東寺のように、五大明王と呼ばれる、主要な明王の中央に配されることも多い。",
     "また、精進のように、素体像を創造される オーナーブローの信号に限られることも多い。"),
    ("s10_bypass", "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。",
     "スマートフォンからインターフォンまでマルキーでライフに対応"),
]


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\s、。,.!?！？「」『』（）()・…ー~〜]", "", s)
    return s


for name, ref, hyp in PAIRS:
    r, h = norm(ref), norm(hyp)
    cer = jiwer.cer(r, h)
    # common prefix length, a crude read on "how far it stays correct"
    n = 0
    for a, b in zip(r, h):
        if a != b:
            break
        n += 1
    print(f"{name}: CER={cer:.3f}  ref_len={len(r)}  hyp_len={len(h)}  "
          f"prefix_ok={n}/{len(r)} ({n/len(r):.0%})")
