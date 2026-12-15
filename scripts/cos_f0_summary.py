#!/usr/bin/env python3
"""Timbre (cos) vs F0 trade-off across similarity-cfg-rate and F0 blending."""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"


def load(p):
    p = os.path.join(AC, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def cos_of(sim_file, group):
    d = load(sim_file)
    if not d:
        return None
    return d["group_means"].get(group, {}).get("mean_cos_ref")


def f0_of(pair_file):
    d = load(pair_file)
    return d["mean_f0_corr_vs_native"] if d else None


ROWS = [
    # label, sim cfg, pre-pitch dir, pre sim file, post dir, post sim file, pair file
    ("sim=0.7, no F0 blend", 0.7, "bridge_v3", "spk_sim_bridge_v3.json", None, None, None),
    ("sim=0.7, alpha=0.7", 0.7, "bridge_v3", "spk_sim_bridge_v3.json",
     "bridge_v6_a0.7", "spk_sim_v6_a0.7.json", "paired_v6_a0.7.json"),
    ("sim=0.85, no F0 blend", 0.85, "bridge_s085", "spk_sim_s085_pre.json", None, None, None),
    ("sim=0.85, alpha=0.7", 0.85, "bridge_s085", "spk_sim_s085_pre.json",
     "bridge_v6_s085_a0.7", "spk_sim_s085_post.json", "paired_v6_s085_a0.7.json"),
    ("sim=1.0, no F0 blend", 1.0, "bridge_s10", "spk_sim_s10_pre.json", None, None, None),
    ("sim=1.0, alpha=0.7", 1.0, "bridge_s10", "spk_sim_s10_pre.json",
     "bridge_v6_s10_a0.7", "spk_sim_s10_post.json", "paired_v6_s10_a0.7.json"),
]


def main():
    print(f"{'variant':26}{'cos(pre-F0)':>13}{'cos(final)':>12}{'F0 corr':>10}")
    print("-" * 61)
    for label, sim, pre_dir, pre_sim, post_dir, post_sim, pair in ROWS:
        c_pre = cos_of(pre_sim, pre_dir)
        c_post = cos_of(post_sim, post_dir) if post_sim else None
        f0 = f0_of(pair) if pair else None
        print(f"{label:26}"
              f"{(f'{c_pre:.3f}' if c_pre else '-'):>13}"
              f"{(f'{c_post:.3f}' if c_post else '-'):>12}"
              f"{(f'{f0:.3f}' if f0 else '-'):>10}")
    print("\nreference points: learner original cos=1.000 (by definition); "
          "upper bound cos=0.649, F0=0.453")


if __name__ == "__main__":
    main()
