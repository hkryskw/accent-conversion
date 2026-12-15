#!/usr/bin/env python3
"""Build the final markdown report for the 10 real recordings (real transcripts)."""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion"
D16 = os.path.join(AC, "my_shadowing_16k")
OUT_DIR = os.path.join(AC, "baseline_outputs")
OUT = os.path.join(OUT_DIR, "report_real10.md")

# (dir name, label, kind)
VARIANTS = [
    ("real10_baseline", "V2 零样本，style=ON（默认）", "eval"),
    ("real10_int09", "V2 零样本，style=ON，intel-cfg 0.9", "eval"),
    ("real10_arstable", "V2 零样本，style=ON，保守 AR 采样", "eval"),
    ("real10_nostyle", "V2 零样本，style=OFF（只换音色）", "eval"),
    ("real10_nostyle_tempo2", "style=OFF + 变速到母语语速", "cer"),
    ("real10_ft1000", "微调 1000 步，style=ON", "eval"),
]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cer_map(tag, kind):
    """file -> CER per variant."""
    if kind == "eval":
        r = load(os.path.join(OUT_DIR, f"eval_report_{tag}.json"))
        if not r:
            return None
        return {os.path.basename(u["source"]): u["cer_converted_vs_gt"]
                for u in r["utterances"]}
    r = load(os.path.join(OUT_DIR, tag, "cer_metrics.json"))
    if not r:
        return None
    return {x["file"]: x["cer"] for x in r["rows"]}


def paired(tag):
    return load(os.path.join(OUT_DIR, f"paired_{tag}.json"))


def main():
    align = load(os.path.join(D16, "alignment.json"))
    src_cer = {p["file"]: p["cer_diag"] for p in align["pairs"]}
    takes = [p["file"] for p in align["pairs"]]

    cers = {tag: cer_map(tag, kind) for tag, _, kind in VARIANTS}
    base_paired = paired("real10_baseline")

    lines = ["# 真实录音评测：10 句 parallel100（真值文稿）", ""]
    lines += [
        "## 输入与对齐",
        "",
        "- 录音：`my_shadowing/` 10 条，48 kHz / 立体声（两轨相关性 0.9999–1.0，实为同一信号），"
        "已降混为 16 kHz 单声道 → `my_shadowing_16k/`",
        f"- 对齐：CER 矩阵 + 匈牙利分配的最优解就是对角线，**{align['identity_hits']}/10**，"
        "即「文件序号 = parallel100 句子序号」成立",
        f"- 源录音（未转换）对真值 CER：**{align['diag_cer_mean']:.4f}**"
        "（其中含 ASR 在同音汉字上的固有误差，如 東寺→当時、襲撃→出撃、禰寝→ねじめ）",
        "- 参考音频：jvs031 `VOICEACTRESS100_050`，刻意避开被评测的第 1–10 句",
        "- 全部固定 `--seed 1234`",
        "",
        "## 可懂度（真 CER，越低越好）",
        "",
    ]

    header = "| 句子 | 源录音 | " + " | ".join(l for _, l, _ in VARIANTS) + " |"
    lines.append(header)
    lines.append("|---|" + "---|" * (1 + len(VARIANTS)))
    for t in takes:
        cells = [f"{src_cer.get(t, float('nan')):.3f}"]
        for tag, _, _ in VARIANTS:
            m = cers.get(tag)
            v = m.get(t) if m else None
            cells.append(f"{v:.3f}" if v is not None else "-")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    mean_cells = [f"**{align['diag_cer_mean']:.3f}**"]
    for tag, _, _ in VARIANTS:
        vals = [v for v in (cers.get(tag) or {}).values() if v is not None]
        mean_cells.append(f"**{sum(vals)/len(vals):.3f}**" if vals else "-")
    lines.append("| **均值** | " + " | ".join(mean_cells) + " |")
    lines.append("")

    # ---- same-sentence native comparison
    lines += [
        "## 与原生同句对比（jvs031 念同一句话）",
        "",
        "| 版本 | F0 相关（转换↔原生同句） | 时长比（转换/原生） |",
        "|---|---|---|",
        f"| **源录音本身** | {base_paired['mean_f0_corr_src_vs_native']:.4f} | "
        f"{base_paired['mean_dur_ratio_src_vs_native']:.4f} |",
    ]
    for tag, label, _ in VARIANTS:
        d = paired(tag)
        if not d:
            continue
        lines.append(f"| {label} | {d['mean_f0_corr_vs_native']:.4f} | "
                     f"{d['mean_dur_ratio_vs_native']:.4f} |")
    lines.append("")

    lines += [
        "## 结论",
        "",
        "1. **对齐成立**：10 条录音与 parallel100 第 1–10 句一一对应，可以直接当真值评测集用。",
        "2. **伤内容的正是 `--convert-style`（AR 口音转换路径）**：关掉后 CER 0.129，"
        "接近源录音 0.102；打开后 0.259，提高 intelligibility-cfg 到 0.9 也压不住（0.271），"
        "把 AR 采样调保守反而更糟（0.480，输出还变长 37%）。",
        "3. **微调 1000 步在真文稿下是负收益**：CER 0.324，比零样本 style=ON 的 0.259 更差"
        "（s06 0.417→0.667、s09 0.296→0.704）。之前基于「ASR(源) 伪标注」得出的"
        "「微调更好」结论不成立，以本表为准。",
        "4. **口音/韵律确实能改善，但要靠 style=OFF + 变速**："
        "F0 与原生同句相关 0.274（源）→ 0.379（style=OFF），再加变速到母语语速后 0.387，"
        "时长比从 1.308 精确压到 1.000，代价是 CER 0.129→0.175（仍优于 style=ON 的 0.259）。",
        "5. **语速是你最可量化的口音特征**：你比母语者慢 31%，而 VC 转换本身完全不改语速"
        "（`length_adjust` 只在 AR 路径生效，style=OFF 时被忽略），必须后处理。",
        "",
        "### 推荐配置（按目标）",
        "",
        "| 目标 | 配置 | CER | 时长比 |",
        "|---|---|---|---|",
        "| 内容最稳（只换音色） | `--no-convert-style` | 0.129 | 1.31 |",
        "| 口音/韵律最接近母语 | `--no-convert-style` + 后处理变速到母语语速 | 0.175 | 1.00 |",
        "| 想要 AR 口音转换 | `--convert-style`（默认采样） | 0.259 | 1.32 |",
        "",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("written ->", OUT)


if __name__ == "__main__":
    main()
