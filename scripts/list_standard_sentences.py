#!/usr/bin/env python3
"""Emit the 10 calibrated JVS sentences with standard text and downstep positions.

Purely a report generator -- it reads the template DB built by
sentence_standard.py build, so the numbers here are exactly what the checker uses.
"""
import json
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

MORAFINAL = jp.MORAFINAL
PAUSE = jp.PAUSE


def mora_list(text):
    """Mora strings from the phone sequence, so the user can see where mora N is."""
    from prosody_features import phones_from_text
    phones = [p["phone"] for p in phones_from_text(text)]
    out, cur = [], []
    for ph in phones:
        if ph in PAUSE:
            continue
        cur.append(ph)
        if ph in MORAFINAL:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def main():
    meta = json.load(open(os.path.join(AC, "dataset", "jvs_sentence_std.json"),
                          encoding="utf-8"))
    tr = jp.transcripts()
    lines = ["# 已标定的 10 个 JVS 句子（可直接拿来录音）", "",
             "> 来源：JVS `parallel100`，标准 = 98 位专业播音员的逐拍中位 F0 轮廓。",
             "> 判定：整句轮廓相关系数 **r ≥ 0.870** 为符合。",
             "> 降点是**诊断提示**，不参与判定。", ""]

    for i, utt in enumerate(sorted(meta["sentences"]), 1):
        m = meta["sentences"][utt]
        text = tr.get(utt, "(missing)")
        ml = mora_list(text)
        downs = m["downsteps"]
        lines.append(f"## {i}. `{utt}`")
        lines.append("")
        lines.append(f"**原文（请照此朗读）**：{text}")
        lines.append("")
        lines.append(f"- 拍数：**{m['morae']}**（模板来自 {m['n_speakers']} 位母语者，"
                     f"逐拍 SD {m['mean_sd_st']:.2f} 半音）")
        if downs:
            lines.append(f"- 标准降点：**{', '.join(f'第{d}拍后' for d in downs)}**")
            noted = []
            for d in downs:
                if 0 < d <= len(ml):
                    noted.append(f"第{d}拍后（`{ml[d-1]}` 之后 → `{ml[d] if d < len(ml) else '(句末)'}`）")
            if noted:
                lines.append(f"  - 具体位置：{'；'.join(noted)}")
        else:
            lines.append("- 标准降点：**无**（整句不需大降，朗读时保持平缓上扬即可）")
        lines.append("")
        lines.append(f"- 逐拍：{' '.join(f'{k+1}:{x}' for k, x in enumerate(ml))}")
        lines.append("")

    lines += ["---", "",
              "## 录音与评测方法", "",
              "录两版同名句子，例如：", "",
              "```",
              "samples/",
              "  VOICEACTRESS100_001_flat.wav     # 故意整句平板不下降",
              "  VOICEACTRESS100_001_standard.wav # 按标准高低起伏",
              "```",
              "",
              "然后分别跑：", "",
              "```bash",
              "cd /mnt/d/自研模型/accent-conversion",
              "/root/ac-env/bin/python scripts/sentence_standard.py check \\",
              "    --utt VOICEACTRESS100_001 --wav samples/VOICEACTRESS100_001_flat.wav",
              "/root/ac-env/bin/python scripts/sentence_standard.py check \\",
              "    --utt VOICEACTRESS100_001 --wav samples/VOICEACTRESS100_001_standard.wav",
              "```", "",
              "wav / m4a / mp3 都行，任意采样率（会自动转 16k 单声道并做电平归一，",
              "与 CTC 对齐器的训练条件一致）。", ""]

    out = os.path.join(AC, "JVS_SENTENCES_FOR_RECORDING.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:200]))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
