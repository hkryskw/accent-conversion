#!/usr/bin/env python3
"""Collect everything the morning report needs."""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion"

t = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                   encoding="utf-8"))
asr = {
    "s01_bypass.wav": "また、精進のように、素体像を創造される オーナーブローの信号に限られることも多い。",
    "s10_bypass.wav": "スマートフォンからインターフォンまでマルキーでライフに対応",
    "jvs000_pred.wav": "また",
}
print("=== reference texts ===")
for k in ("s01.wav", "s10.wav"):
    print(f"  {k}: {t[k]}")

print("\n=== synthesised ASR vs reference ===")
for k, v in asr.items():
    base = os.path.basename(k if isinstance(k, str) else str(k))
    name = v.get("text", "") if isinstance(v, dict) else str(v)
    src = base.replace("_bypass", "").replace("_pred", "").replace(".wav", "")
    key = src + ".wav" if (src + ".wav") in t else None
    ref = t.get(key, "(no reference)")
    print(f"  {base}")
    print(f"    ref: {ref}")
    print(f"    asr: {name}")

print("\n=== p4 synth inventory ===")
d = os.path.join(AC, "baseline_outputs", "p4_synth")
for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    print(f"  {f:26} {os.path.getsize(p)/1024:8.1f} KB")

print("\n=== p4 report ===")
rp = os.path.join(AC, "dataset", "p4_report.json")
if os.path.exists(rp):
    r = json.load(open(rp, encoding="utf-8"))
    for it in r["items"]:
        print(f"  {it['file']:10} orig {it['orig_s']:.2f}s  bypass {it['bypass_s']:.2f}s  "
              f"pred {it['pred_s']:.2f}s")
