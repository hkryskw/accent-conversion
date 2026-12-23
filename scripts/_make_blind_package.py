#!/usr/bin/env python3
"""Build a blind listening package for the learner's s01-s10.

Each item gives three loudness-matched files, labelled A/B/C in a random order:
  original (the learner's recording)
  repaired (WORLD, strength 0.6 / max_shift 2.5, target = 98-speaker harvest median)
  native   (one JVS speaker's real recording of the same sentence)

Writes samples/blind_eval/: item01_A.wav ... + key.json + README.txt + ratings_template.csv
"""
import csv
import json
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

TEXTS = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                       encoding="utf-8"))
OUT = os.path.join(AC, "samples/blind_eval_psola")
os.makedirs(OUT, exist_ok=True)
TARGET_RMS = 10 ** (-20 / 20)


def norm(path, dst):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    y = y * (TARGET_RMS / rms)
    peak = float(np.abs(y).max())
    if peak > 0.98:
        y *= 0.98 / peak
    sf.write(dst, y.astype("float32"), sr)
    return sr


rng = np.random.default_rng(20261223)
labels = ["A", "B", "C"]
key = {}
rows = []
for i in range(1, 11):
    name = f"s{i:02d}.wav"
    utt = f"VOICEACTRESS100_{i:03d}"
    text = TEXTS.get(name, "")
    orig = os.path.join(AC, "my_shadowing_16k", name)
    fix = os.path.join(AC, "samples/eval_s01_s10_psola",
                       f"s{i:02d}_to_template.wav")
    if not os.path.exists(fix):
        print("missing repaired file:", fix)
        continue
    d = np.load(os.path.join(AC, "dataset/native_eval_cache", f"{utt}_harvest.npz"),
                allow_pickle=True)
    ids = [str(s) for s in d["speakers"]]
    spk = ids[(i * 7) % len(ids)]
    native = os.path.join(jp.JVS, spk, "parallel100", "wav24kHz16bit", f"{utt}.wav")
    order = rng.permutation(3)
    kinds = ["original", "repaired_template", "native"]
    key[f"item{i:02d}"] = {"text": text, "native_speaker": spk}
    for lab, idx in zip(labels, order):
        kind = kinds[int(idx)]
        src = {"original": orig, "repaired_template": fix, "native": native}[kind]
        dst = os.path.join(OUT, f"item{i:02d}_{lab}.wav")
        norm(src, dst)
        key[f"item{i:02d}"][lab] = kind
    rows.append({"item": f"item{i:02d}", "text": text})

json.dump(key, open(os.path.join(OUT, "key.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
with open(os.path.join(OUT, "items.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["item", "text"])
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(OUT, "ratings_template.csv"), "w", newline="",
          encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["item", "label", "naturalness_1_5", "tokyo_accent_1_5",
                "same_speaker_as_original_0_1", "artifact_0_1"])
    for r in rows:
        for lab in labels:
            w.writerow([r["item"], lab, "", "", "", ""])

open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8").write(
    """ブラインド評価 / 盲听测试

每个 itemXX 有 A/B/C 三个等响度文件，顺序是随机的，其中：
  - 1 个是学习者原录音
  - 1 个是修复后（目标=98位母语者的中位轮廓）
  - 1 个是另一位母语者的真实录音（同一句话）
你事先不知道哪个是哪个。

听法：用耳机，先读句子（items.csv 里有文本），然后对每个文件打分：
  1) naturalness_1_5        自然度 1-5（1 很不自然，5 很自然）
  2) tokyo_accent_1_5       重音/アクセント 像不像东京式标准日语 1-5
  3) same_speaker_as_original_0_1   是否和原录音是同一个人（1=是，0=否，不确定填 9）
  4) artifact_0_1           有没有电流声/金属声/咔哒声等人工痕迹（1=有，0=没有）
另外想请你写下：在原录音和修复版之间，哪个听起来更自然？更接近东京腔？
（可以在 CSV 最后自己加备注）

听完再看 key.json。
""")

print("wrote", len(rows), "items to", OUT)
