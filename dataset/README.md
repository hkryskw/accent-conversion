# 数据资产说明

这里只保留运行 `accent_api.py` 所需的最小资产（约 19 MB）。

| 文件 | 大小 | 说明 |
|---|---|---|
| `ctc/ctc_testaudio.pt` | 14.5 MB | CTC 音素对齐模型（3.8 M 参数），基于 JVS 语音训练 |
| `prosody_seq_probe/model_final.pt` | 1.6 MB | 逐拍 BiGRU 轮廓预测模型（0.414 M 参数），训练自 JVS 100 说话人 |
| `jvs100_style_vectors.npz` | ~40 KB | 97 位 JVS 声优的 10 维韵律风格向量、标准化参数、音色特征与逐拍音域跨度（`mora_span_st`）|
| `jvs_sentence_std_100.npz` / `.json` | 各 ~50 KB | 100 句 JVS 母语中位轮廓模板（`--utt` 旧接口用）|

## 来源与许可

以上文件均**派生自 JVS Corpus**（Japanese Voice Style Corpus，100 位说话人）。
JVS 语料的许可是 **CC-BY-SA 4.0**：再分发这些派生统计/模型时，请

1. 保留 JVS 的署名；
2. 以相同许可（CC-BY-SA 4.0）发布这些派生文件。

JVS 语料主页：<https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus>

## 风格库字段（`jvs100_style_vectors.npz`）

- `speaker_ids`：`jvs001`…（剔除 3 人后为 97 人）
- `feature_names`：10 维韵律特征名（语速/音域/停顿/起音/跌落/下倾/元音占比/特殊拍等）
- `prosody_features`：原始 (97, 10)
- `scaler_mean` / `scaler_std`：标准化参数
- `prosody_vectors`：标准化后 L2 归一化的 (97, 10) 向量
- `timbre_*`：音色锁定档案（f0 中位/p05/p95、合法音域、F1–F3、HNR、噪声底）
- `mora_span_st`：每位声优的逐拍音域跨度（半音，API 风格缩放用）
- `dropped_speakers` / `dropped_reasons`：被剔除的声优与原因

> 被剔除的 3 位：jvs006 / jvs028（20 句全部缺 lab/mon 标注）、jvs071（平均停顿
> 1410.9 ms，11.5 MAD 离群；库的清洗规则是任何一维偏离中位 > 5 MAD 即剔除）。
