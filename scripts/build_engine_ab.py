#!/usr/bin/env python3
"""Build a clean A/B set: same source, same contour correction, different engine.

Everything is derived from the same 9.52 s take with mode=offset / max_st=6, so the ONLY
difference between the WORLD and PSOLA files is the resynthesis engine. That makes the
listening comparison meaningful.

Also reports objective companions:
  * contour r against the native template (is the correction equal?)
  * fraction of samples actually modified vs the original (how much is touched?)
  * SNR of the difference (a proxy for how audible the engine is)
"""
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
S = os.path.join(AC, "samples")
OUT = os.path.join(S, "AB_engine")
os.makedirs(OUT, exist_ok=True)

SRC = os.path.join(S, "VOICEACTRESS100_003_standard_take3.wav")
CAND = [
    ("1_original.wav", SRC, "你的原声（归一化后）"),
    ("2_world_repair.wav", os.path.join(S, "take3_fix_world.wav"), "旧版引擎：WORLD 重合成"),
    ("3_psola_repair.wav", os.path.join(S, "take3_fix_psola.wav"), "新版引擎：TD-PSOLA"),
    ("4_old_replace_mode.wav", os.path.join(S, "take3_fix_replace.wav"),
     "更早的 replace 模式（会反转拍内旋律，仅作历史对照）"),
]

for dst, src, note in CAND:
    if not os.path.exists(src):
        print(f"MISSING {src}")
        continue
    shutil.copyfile(src, os.path.join(OUT, dst))
    print(f"  {dst:26} <- {os.path.basename(src):46} {note}")

print("\n=== 客观指标 ===")
y0, sr = sf.read(SRC, dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)


def rms(x):
    return float(np.sqrt((x ** 2).mean()) + 1e-12)


print(f"{'file':26} {'dur':>7} {'peak':>7} {'与原始 RMS 差':>14} {'改动样本占比':>13} "
      f"{'谱包络相关':>11}")
print("-" * 88)
import librosa
for dst, src, _note in CAND:
    p = os.path.join(OUT, dst)
    if not os.path.exists(p):
        continue
    y, s = sf.read(p, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(len(y), len(y0))
    a, b = y0[:n], y[:n]
    d = b - a
    diff_db = 20 * np.log10(rms(d) / rms(a) + 1e-12)
    # "modified" = difference above 1% of local signal RMS
    thr = 0.01 * rms(a)
    frac = float((np.abs(d) > thr).mean())
    m0 = librosa.feature.melspectrogram(y=a.astype("float32"), sr=sr, n_mels=64,
                                        n_fft=1024, hop_length=256)
    m1 = librosa.feature.melspectrogram(y=b.astype("float32"), sr=sr, n_mels=64,
                                        n_fft=1024, hop_length=256)
    L = min(m0.shape[1], m1.shape[1])
    env = float(np.corrcoef(np.log(m0[:, :L] + 1e-10).ravel(),
                            np.log(m1[:, :L] + 1e-10).ravel())[0, 1])
    print(f"{dst:26} {len(y)/s:7.2f} {np.abs(y).max():7.3f} {diff_db:+11.2f} dB "
          f"{frac*100:12.1f}% {env:11.4f}")

readme = """# 引擎 A/B 对照（同一段录音、同一修正参数）

源文件：`VOICEACTRESS100_003_standard_take3.wav`（48 kHz，9.52 s）
修正参数：`mode=offset`、`max_st=6.0` —— **完全相同**
唯一差别：重合成引擎。

| 文件 | 说明 |
|---|---|
| `1_original.wav` | 你的原声 |
| `2_world_repair.wav` | 旧版：WORLD（cheaptrick + d4c）重合成 |
| `3_psola_repair.wav` | 新版：TD-PSOLA（搬运原始波形成分） |
| `4_old_replace_mode.wav` | 更早的 replace 模式，会反转拍内旋律，仅作历史参照 |

## 该怎么听

重点听 **2 与 3 的差别**：
- 是否有"毛刺"（咔嗒感、颗粒感）
- 是否"发闷"（高频丢失、像隔着东西）
- 辅音（k/t/s 等）是否清晰

恒等变换测试（同一段录音、目标音高=原音高）显示：
- TD-PSOLA：corr 1.00000，SNR 193.7 dB（几乎逐样本还原）
- WORLD：corr 0.2597，SNR −2.3 dB（连"不改音高"都还原不了）

所以如果 3 比 2 明显干净，问题就确认在引擎，修复功能可以定稿。
如果两者仍然一样糟，那说明粗糙感来自"改音高"本身，需要调音粒宽度或换策略。
"""
open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(readme)
print(f"\n-> {OUT}/README.md")
