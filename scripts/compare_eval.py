#!/usr/bin/env python3
"""Compare baseline vs fine-tuned eval reports into a markdown table."""
import argparse
import json
import os

BASE = "/mnt/d/自研模型/accent-conversion/baseline_outputs"


def load(tag):
    p = os.path.join(BASE, f"eval_report_{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["baseline", "finetuned"])
    ap.add_argument("--out", default=os.path.join(BASE, "comparison.md"))
    args = ap.parse_args()

    reports = {t: load(t) for t in args.tags}
    reports = {k: v for k, v in reports.items() if v}
    if not reports:
        raise SystemExit("no eval reports found")

    keys = [
        ("mean_cer_source", "CER source (ASR floor)"),
        ("mean_cer_converted", "CER converted"),
        ("mean_f0_corr_src_conv", "F0 corr source↔converted"),
        ("mean_f0_corr_conv_ref", "F0 corr converted↔reference"),
        ("mean_duration_ratio", "duration ratio"),
        ("ref_cer_asr_floor", "reference ASR CER floor"),
    ]
    tags = list(reports)
    lines = ["# Baseline vs fine-tuned (Seed-VC V2, ref=jvs031)", ""]
    ref = reports[tags[0]]
    lines += [
        f"- sources: `{ref['sources_origin']}` ({ref['n_utterances']} utterances)",
        f"- reference speaker: `{ref['ref_speaker']}` / `{ref['ref_utt']}`",
        f"- convert_style: {ref['convert_style']}, diffusion steps 25, "
        f"cfg sim/int 0.7/0.7",
        "",
        "| metric | " + " | ".join(tags) + " |",
        "|---|" + "---|" * len(tags),
    ]
    for k, label in keys:
        lines.append(f"| {label} | " + " | ".join(fmt(reports[t].get(k)) for t in tags) + " |")

    lines += ["", "## Per utterance", ""]
    lines.append("| source | " + " | ".join(
        f"{t} CER | {t} F0corr" for t in tags) + " |")
    lines.append("|---|" + "---|" * (2 * len(tags)))
    srcs = [u["source"] for u in ref["utterances"]]
    for src in srcs:
        cells = []
        for t in tags:
            row = next((u for u in reports[t]["utterances"] if u["source"] == src), None)
            cells += [fmt(row["cer_converted_vs_gt"]) if row else "-",
                      fmt(row["f0_corr_source_converted"]) if row else "-"]
        lines.append(f"| {os.path.basename(src)} | " + " | ".join(cells) + " |")

    lines += ["", "> CER is measured against ASR(source) when no manual transcript exists "
              "(content-preservation proxy, not true accuracy)."]
    text = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("written ->", args.out)


if __name__ == "__main__":
    main()
