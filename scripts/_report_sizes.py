#!/usr/bin/env python3
"""Report the size of every model and dataset artefact currently in the pipeline."""
import os

AC = "/mnt/d/自研模型/accent-conversion"


def size(p):
    return os.path.getsize(p) / 1048576.0 if os.path.exists(p) else None


items = [
    ("BiGRU 音高标准（生产）", "dataset/prosody_seq_probe/model_final.pt"),
    ("CTC 对齐模型", "dataset/ctc/ctc_testaudio.pt"),
    ("韵律模型 dur（旧）", "dataset/prosody_model/dur.joblib"),
    ("韵律模型 f0（旧）", "dataset/prosody_model/f0.joblib"),
    ("韵律模型 dur（acc 实验）", "dataset/prosody_model_acc/dur.joblib"),
    ("韵律模型 f0（acc 实验）", "dataset/prosody_model_acc/f0.joblib"),
    ("100 句模板 npz", "dataset/jvs_sentence_std_100.npz"),
    ("100 句模板 json", "dataset/jvs_sentence_std_100.json"),
    ("女声模板 npz", "dataset/jvs_sentence_std_100_female.npz"),
    ("男声模板 npz", "dataset/jvs_sentence_std_100_male.npz"),
    ("JVS 轮廓缓存", "dataset/jvs_contours_all100.npz"),
    ("训练数据 pairs.parquet", "dataset/pairs.parquet"),
]
print(f"  {'artifact':26} {'file':52} {'MB':>8}")
for name, rel in items:
    p = os.path.join(AC, rel)
    v = size(p)
    print(f"  {name:26} {rel:52} {v:8.2f}" if v is not None else
          f"  {name:26} {rel:52} {'MISSING':>8}")

import torch
p = os.path.join(AC, "dataset/prosody_seq_probe/model_final.pt")
sd = torch.load(p, map_location="cpu")
n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
print(f"\n  BiGRU 参数量: {n:,} ({n/1e6:.3f} M)")

try:
    ck = torch.load(os.path.join(AC, "dataset/ctc/ctc_testaudio.pt"), map_location="cpu")
    if isinstance(ck, dict) and "state_dict" in ck:
        ck = ck["state_dict"]
    n2 = sum(v.numel() for v in ck.values() if hasattr(v, "numel"))
    print(f"  CTC 参数量: {n2:,} ({n2/1e6:.2f} M)")
except Exception as e:
    print(f"  CTC 参数量读取失败: {type(e).__name__}")

import json
m = json.load(open(os.path.join(AC, "dataset/prosody_seq_probe/result.json"), encoding="utf-8"))
print(f"\n  BiGRU 未见句子 mean r {m['mean_r']:.3f}   p10 {m['p10']:.3f}   "
      f"n={m['n_test']}")
print(f"  训练数据: 12232 utt / 2948 文本 / 106 拍上下文样例")
