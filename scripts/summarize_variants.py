#!/usr/bin/env python3
"""Summarise the bridge variants into one trade-off table."""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"

VARIANTS = [
    ("v3  (no F0)", "bridge_v3", "bridge_v3"),
    ("v5  (alpha=1.0)", "bridge_v5_learner", "bridge_v5_learner"),
    ("v6  (alpha=0.3)", "bridge_v6_a0.3", "v6_a0.3"),
    ("v6  (alpha=0.5)", "bridge_v6_a0.5", "v6_a0.5"),
    ("v6  (alpha=0.7)", "bridge_v6_a0.7", "v6_a0.7"),
]


def load(path):
    p = os.path.join(AC, path)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    print(f"{'variant':18}{'CER':>8}{'F0corr':>9}{'cos(you)':>10}{'dur':>8}")
    print("-" * 53)
    for label, d, tag in VARIANTS:
        cer = load(os.path.join(d, "cer_metrics.json"))
        pair = load(f"paired_{tag}.json")
        sim = load(f"spk_sim_{tag}.json")
        c = f"{cer['mean_cer']:.3f}" if cer else "-"
        dur = f"{cer['mean_dur_ratio_vs_native']:.3f}" if cer else "-"
        f0c = f"{pair['mean_f0_corr_vs_native']:.3f}" if pair else "-"
        cosv = "-"
        if sim:
            gm = sim.get("group_means", {})
            if d in gm:
                cosv = f"{gm[d]['mean_cos_ref']:.3f}"
        print(f"{label:18}{c:>8}{f0c:>9}{cosv:>10}{dur:>8}")
    print("\n(learner original: CER 0.102 / F0 0.328 / dur 1.163; "
          "upper bound: CER 0.047 / F0 0.453 / dur 0.999)")


if __name__ == "__main__":
    main()
