#!/usr/bin/env python3
"""What does ASR actually hear for s08 across versions? Is 給料 replaced by 収入?"""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
GT = "シャンチーの専業プロは、チームから支払われる給料と、対局費を、主な収入としている。"

DIRS = ["bridge_post_rb", "bridge_v14_postrb", "bridge_v3"]


def main():
    print("GT:", GT)
    print()
    for d in DIRS:
        p = os.path.join(AC, d, "cer_metrics.json")
        if not os.path.exists(p):
            print(f"{d:22} (no metrics)")
            continue
        rows = json.load(open(p, encoding="utf-8"))
        r = next((x for x in rows["rows"] if x["file"] == "s08.wav"), None)
        if not r:
            print(f"{d:22} (no s08)")
            continue
        print(f"{d:22} CER={r['cer']:.3f}")
        print(f"   ASR: {r['asr']}")
    print()
    # also raw asr dump if present
    p = os.path.join(AC, "bridge_v10_phonealign", "asr_ceronly.json")
    if os.path.exists(p):
        for r in json.load(open(p, encoding="utf-8")):
            if "s08" in r["path"]:
                print("raw v10 asr:", r["text"])
    p = os.path.join(AC, "bridge_v3", "asr_ceronly.json")
    if os.path.exists(p):
        for r in json.load(open(p, encoding="utf-8")):
            if "s08" in r["path"]:
                print("raw v3  asr:", r["text"])


if __name__ == "__main__":
    main()
