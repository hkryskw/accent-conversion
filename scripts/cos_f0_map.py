#!/usr/bin/env python3
"""Final cos vs F0 map for the held-out takes (zero-shot vs speaker-fine-tuned)."""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
HELD = ["s04.wav", "s06.wav", "s08.wav", "s10.wav"]


def load(p):
    p = os.path.join(AC, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def cos_map(sim, group):
    d = load(sim)
    return ({os.path.basename(r["source"]): r["cos_to_reference"]
             for r in d["rows"] if r["group"] == group} if d else {})


def f0_map(pair):
    d = load(pair)
    return ({os.path.basename(r["file"]): r["f0_corr_vs_native"]
             for r in d["rows"]} if d else {})


def cer_map(dirname):
    d = load(os.path.join(dirname, "cer_metrics.json"))
    return {r["file"]: r["cer"] for r in d["rows"]} if d else {}


ROWS = [
    ("zero-shot  alpha=0 (no F0)", "spk_sim_bridge_v3.json", "bridge_v3",
     "paired_bridge_v3.json", "bridge_v3"),
    ("zero-shot  alpha=0.7", "spk_sim_v6_a0.7.json", "bridge_v6_a0.7",
     "paired_v6_a0.7.json", "bridge_v6_a0.7"),
    ("speaker-FT  alpha=0 (no F0)", "spk_sim_ft500.json", "bridge_ft500", None, None),
    ("speaker-FT  alpha=0.7", "spk_sim_ft500.json", "bridge_ft500_f0",
     "paired_ft500_f0.json", "bridge_ft500_f0"),
    ("speaker-FT  alpha=0.9", "spk_sim_ft500_a09.json", "bridge_ft500_a09",
     "paired_ft500_a09.json", None),
    ("speaker-FT  alpha=1.0", "spk_sim_ft500_a10.json", "bridge_ft500_a10",
     "paired_ft500_a10.json", None),
]


def main():
    print(f"{'variant (held-out 4)':<30}{'cos':>8}{'F0corr':>9}{'CER':>8}")
    print("-" * 55)
    for label, sim, group, pair, cerdir in ROWS:
        c = mean([cos_map(sim, group).get(f) for f in HELD])
        f = mean([f0_map(pair).get(f) for f in HELD]) if pair else None
        e = mean([cer_map(cerdir).get(f) for f in HELD]) if cerdir else None
        print(f"{label:<30}"
              f"{(f'{c:.3f}' if c else '-'):>8}"
              f"{(f'{f:.3f}' if f else '-'):>9}"
              f"{(f'{e:.3f}' if e else '-'):>8}")
    print("\nlearner original on these 4: F0 0.272, CER 0.125 "
          "(source row of the paired/cer files)")


if __name__ == "__main__":
    main()
