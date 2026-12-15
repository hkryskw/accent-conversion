#!/usr/bin/env python3
"""Apples-to-apples: zero-shot vs speaker-fine-tuned on the SAME held-out takes."""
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


def cos_by_file(sim_json, group):
    d = load(sim_json)
    if not d:
        return {}
    return {os.path.basename(r["source"]): r["cos_to_reference"]
            for r in d["rows"] if r["group"] == group}


def f0_by_file(pair_json):
    d = load(pair_json)
    if not d:
        return {}
    return {os.path.basename(r["file"]): r["f0_corr_vs_native"] for r in d["rows"]}


def cer_by_file(dirname):
    d = load(os.path.join(dirname, "cer_metrics.json"))
    if not d:
        return {}
    return {r["file"]: r["cer"] for r in d["rows"]}


def report(label, cos, f0, cer):
    def f(d, key):
        v = mean([d.get(k) for k in HELD])
        return f"{v:>8.3f}" if v is not None else f"{'-':>8}"
    print(f"{label:<34}{f(cos,'cos')}{f(f0,'f0'):>9}{f(cer,'cer'):>8}")


def main():
    print(f"{'variant (held-out 4 takes)':<34}{'cos':>8}{'F0corr':>9}{'CER':>8}")
    print("-" * 59)

    # zero-shot, no F0 change (bridge_v3)
    report("zero-shot, no F0 blend",
           cos_by_file("spk_sim_bridge_v3.json", "bridge_v3"),
           f0_by_file("paired_bridge_v3.json"),
           cer_by_file("bridge_v3"))

    # zero-shot + F0 alpha=0.7
    report("zero-shot + F0 a=0.7",
           cos_by_file("spk_sim_v6_a0.7.json", "bridge_v6_a0.7"),
           f0_by_file("paired_v6_a0.7.json"),
           cer_by_file("bridge_v6_a0.7"))

    # fine-tuned, no F0 change
    report("speaker-FT, no F0 blend",
           cos_by_file("spk_sim_ft500.json", "bridge_ft500"),
           {}, {})

    # fine-tuned + F0 alpha=0.7
    report("speaker-FT + F0 a=0.7",
           cos_by_file("spk_sim_ft500.json", "bridge_ft500_f0"),
           f0_by_file("paired_ft500_f0.json"),
           cer_by_file("bridge_ft500_f0"))


if __name__ == "__main__":
    main()
