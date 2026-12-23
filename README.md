# 日语声调（ピッチアクセント）轮廓修复

用**纯声学信号处理**修正日语朗读的**音高重音轮廓**：保留你的音色、保留你的逐词时序，
不重新发音、不做语音合成、不做声纹转换、不切分/重排音频。

- 输入：一条录音（任意常见格式）+ 正确文本
- 输出：音高轮廓被修正、**时长逐样本不变**的录音
- 默认引擎 **PSOLA**（时域波形保持）+ **单轮全修**（`strength=1.0`、`max_shift_st=8.0`）；
  需要更少的改动量可手动调低强度

> 这不是打分/考试工具——不输出「合格/不合格」，只做修正并给出与标准的轮廓相关度 `r`
> 供参考。

---

## 特性

| 能力 | 说明 |
|---|---|
| 任意文本对齐 | CTC 音素对齐（pyopenjtalk G2P），文本驱动，不需要先验音素标注 |
| 目标轮廓 | 逐拍 BiGRU 韵律模型（0.414 M 参数，输出相对半音轮廓），训练自 JVS 100 说话人 |
| 风格匹配 | 与 97 位 JVS 母语声优的 10 维韵律向量做余弦匹配（不含绝对 F0），把目标轮廓缩放到匹配者的音域跨度 |
| 修复 | PSOLA 时域移动（未改动区域逐样本保持原样）；100 ms 余弦缓冲；有声岛内平滑；相位对齐 + 等功率拼接 |
| 保持时长 | 不做任何时间拉伸/切分；输出帧数与输入一致 |
| 安全保护 | 说话人自身音域门控 [-10,+12] st、近无声段保护、峰值保护（>0.95 自动缩放） |
| 引擎可选 | `psola`（默认，推荐）、`world`、`bigvgan`（实验性，慎用，见「已知问题」） |

## 安装

要求：Python 3.10；Linux/WSL（在 WSL Ubuntu 22.04 + CUDA 12 环境验证）；`ffmpeg`（读取非 WAV 输入）。

```bash
pip install -r requirements.txt
```

> `pyopenjtalk` 需要构建依赖（`cmake`、`gcc`）；纯 CPU 也能运行，GPU 非必需（`torch` 用于对齐/韵律模型）。

### 随仓库提供的数据文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `dataset/ctc/ctc_testaudio.pt` | 14.5 MB | 音素 CTC 对齐模型 |
| `dataset/prosody_seq_probe/model_final.pt` | 1.6 MB | 逐拍 BiGRU 目标轮廓预测 |
| `dataset/jvs100_style_vectors.npz` | 30 KB | 97 位 JVS 声优风格向量 + 缩放因子 |
| `dataset/jvs_sentence_std_100.npz` / `.json` | 各 50 KB | 100 句母语中位轮廓模板（`--utt` 旧接口用） |

这些文件由 JVS 语料的统计/模型派生而来，**再分发请遵守 JVS 的许可（CC-BY-SA 4.0）并署名**。

### 关于声码器 / 引擎

| 引擎 | 状态 |
|---|---|
| `psola`（默认）| **已包含**：`scripts/psola.py`（纯 numpy 实现）；未改动区域逐样本等于原声，音质最接近原录音 |
| `world` | **已包含**：由 `requirements.txt` 安装的 `pyworld` 提供。注意：WORLD 重合成本身就会改变波形/相位（identity 测试 corr 0.26 / SNR −2.3 dB），低电平录音上易带「覆盖感/电流声」，建议仅作对比 |
| `bigvgan` | **未包含**（实验性）：需要 `seed-vc` 的 `modules/bigvgan` 代码和 `nvidia/bigvgan_v2_22khz_80band_256x` 权重（约 430 MB）。在低电平录音上曾产生严重电流声，**不推荐使用**，默认关闭 |
| ESPnet VITS / Seed-VC / faster-whisper | **未包含**：仅用于研究阶段的 TTS 对照与转写，不属于 `accent_api` |

`scripts/` 目录里保留了研究阶段的全量脚本（含 TTS/Seed-VC 相关），但默认 API 路径不会调用它们。

## 快速开始

### Python API

```python
from accent_api import repair_file, repair_array, analyze_file

# 修一条录音（默认：PSOLA、单轮全修 strength=1.0 / max_shift_st=8.0、自动风格匹配）
info = repair_file("take.wav", "心からの自信が満ちた", "take_fixed.wav")
print(info["r_before"], "->", info["r_after"], info["final_dur_s"])

# 不写文件，直接拿数组（返回值：audio, sr, info）
y, sr, info = repair_array(audio, sample_rate, "見て見て、あのさ、この飼い主は")

# 只分析：音色档案 + 韵律向量 + Top-3 声优匹配
res = analyze_file("take.wav", "心からの自信が満ちた")
print(res["matches"])
```

### 命令行

```bash
# 修复（默认单轮全修、PSOLA）
python accent_api.py repair --wav take.wav --text "心からの自信が満ちた" --out fixed.wav

# 多句文本（按 。！？ 分段做轮廓预测，但音频仍是整段一次合成）
python accent_api.py repair --wav long.wav \
    --text "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、左側の追加書類受付へお進みください。前回の受付票と追加の書類を係員へお渡しください。"

# 分析
python accent_api.py analyze --wav take.wav --text "心からの自信が満ちた"

# 更低影响：对数压缩 / 死区
python accent_api.py repair --wav take.wav --text "…" --out fixed.wav --curve log --tau-st 1.0
python accent_api.py repair --wav take.wav --text "…" --out fixed.wav --deadzone-st 0.5
```

## API 参考

### `repair_file(wav, text=None, out=None, *, text_parts=None, engine="psola", strength=1.0, max_shift_st=8.0, style=True, curve="linear", tau_st=1.0, deadzone_st=0.0, verbose=False)`

| 参数 | 默认 | 说明 |
|---|---|---|
| `wav` | — | 输入路径 |
| `text` | — | 转写文本（按 `。！？` 自动分成预测句段）|
| `out` | `<wav>_fixed.wav` | 输出 WAV 路径（保持输入采样率/时长）|
| `text_parts` | None | 显式句段列表，覆盖 `text` |
| `engine` | `"psola"` | `psola`（默认/推荐）、`world`、`bigvgan`（实验性）|
| `strength` | `1.0` | 修正量比例（默认全修，单轮）；实际偏移 = `strength × clip(field, ±max_shift_st)` |
| `max_shift_st` | `8.0` | 每帧最大偏移（半音）；默认 8.0，实际由修正场决定（本机语料最大约 ±6.8 st）|
| `style` | `True` | 把目标轮廓缩放到最接近的 JVS 声优的逐拍音域跨度 |
| `curve` | `"linear"` | 或 `"log"`：`sign(f)·τ·ln(1+|f|/τ)`，压缩大偏差 |
| `tau_st` | `1.0` | 对数曲线尺度 |
| `deadzone_st` | `0.0` | 幅度小于此值的场直接忽略（死区）|

返回字典（主要字段）：`r_before`、`r_after`（逐拍轮廓与目标的 Pearson 相关）、
`base_hz_before`、`target_median_hz`、`final_dur_s`、`ctc_score`、`source`、
`engine`、`strength`、`max_shift_st`、`style`（匹配到的声优、余弦、缩放），以及 `out`。

### `repair_array(audio, sr, text=None, *, text_parts=None, **kwargs)`

同上，但输入是 `numpy` 数组；返回 `(audio_out, sr_out, info)`。输入若为立体声会取均值。

### `analyze_file(wav, text, top_k=3)` / `match_speakers(wav, text, top_k=3)`

返回：`ctc_score`、`morae`、`timbre_profile`（f0 中位/p05/p95、合法音域、F1-F3、HNR、噪声底）、
`prosody_raw`（10 维原始特征）、`prosody_vector`（标准化向量）、`matches`（Top-k 声优 + 余弦）。

## 它怎么工作

```
录音 ──► 16 kHz 归一化 ──► CTC 音素对齐（逐拍 F0）
文本 ──► pyopenjtalk 音素 ──► BiGRU 逐拍轮廓 ──(× 匹配声优的跨度/预测跨度)──► 目标轮廓
                                 │
   修正场 = 目标轮廓 − 学习者的逐拍轮廓（半音）
   ├─ 每个有声岛内 150 ms 高斯平滑（不跨清音）
   ├─ 中位数归零（不改变说话人整体音高）
   ├─ applied = strength · clip(field, ±max_shift_st)   # 默认单轮全修 1.0 / 8.0
   ├─ 100 ms 余弦缓冲：从拼接点 0 平滑爬升，有声岛内限斜率
   └─ 拼接点优先选「清辅音/停顿的正中」（无周期相位可抵消），否则 ±100 ms 外边界
        ▼
   PSOLA 按目标 F0 移动原声颗粒（时域；不重新估计频谱包络）
        ▼
   与原声做 +-8 ms 相位对齐 + 12 ms 等功率（sin/cos）交叉淡化
        ▼
   近无声段保护（回到原声）+ 峰值保护（>0.95 时等比缩放）
        ▼
   输出：与输入等长、等采样率的修复后音频
```

几个关键设计（都有实测依据）：

- **100 ms 余弦缓冲**：修正量在掩码边缘不再「台阶式」归零，避免了听感上的「顿」；
- **拼接点放到清辅音/停顿中间**：这些区间没有周期波形，天然不存在相位抵消；
- **相位对齐 + 等功率淡化**：`world`/`bigvgan` 重合成与原声相位无关，线性交叉淡化在
  反相时会掉 6 dB（实测 11.895 s 处 −38.3 dBFS）；对齐后回到 −32.6 dBFS。PSOLA 路径的
  未改动区域本就逐样本一致，不需要这一步兜底；
- **只在有声岛内平滑**：避免单个元音出现「先凹后凸」的勺形。

## 实测效果（示例，`engine=psola`, 单轮全修）

| 录音 | 文本 | r_before → r_after |
|---|---|---|
| rec15 | 見て見て、あのさあ、この飼い主は | 0.315 → **0.613** |
| rec16 | 見て見て、あのさ、この飼い主は | 0.404 → **0.983** |
| rec17 | 心からの自信が満ちた | 0.837 → **0.978** |

`r` 是逐拍 F0 轮廓与模型目标的 Pearson 相关（不是对母语者的绝对评分）。
风格匹配的 Top-1 余弦在 0.48–0.85 之间；女声示例（短句）Top-1 可达 0.84。

> 长句提示：26.26 s 长句（long13）单轮全修 PSOLA 的轮廓 r（harvest）为 0.801、
> 内部 parselmouth r 0.539；WORLD 全修的内部 r 更高（0.895）但听感上电流声严重，故
> 不推荐。**全修只做单轮**：第二轮/多轮没有可靠收益（s01 全修 0.940→0.857），不要迭代。

## 已知限制 / 注意

- **只改 F0 轮廓**。不修改辅音/元音音色、不修改语速与时长；「带口音的发音」本身
  （错误的辅音/元音）不在这个工具的能力范围内。
- **文本必须正确**：对齐/目标都由文本驱动，文本错会带来错误修正。
- **OpenJTalk 的重音词典并非百分之百**：个别词可能给出与规范不同的重音；
  这是目前音高重音判断的主要不确定来源。
- **默认已是单轮全修**（PSOLA，`strength=1.0 / max_shift_st=8.0`）。`engine=world` 或
  `bigvgan` 在全修下会产生明显电流声，不建议；`strength`/`max_shift_st` 再调大没有意义。
  **不要对全修结果再做第二轮**：实测第二轮会退化或因指标噪声而乱改。
- **BigVGAN 实验性**：22.05 kHz BigVGAN v2 在某些低电平录音上会产生明显的电流声，
  不推荐使用；需 `seed-vc` 的 BigVGAN 代码与模型缓存。默认引擎是 PSOLA；
  WORLD 已退居为对比选项（见「关于声码器/引擎」）。
- **输入人声非常轻也没问题**（内部会先归一到 −25 dBFS），但过度安静的段落会被保护而不修。
- **风格匹配是「韵律相似」不是「音色相似」**：它故意不使用绝对 F0。
- 100 句 JVS 模板、风格库与 BiGRU 标签均来自 JVS 语料，发布时请遵守其许可。

## 目录（发布版）

```
accent_api.py              对外 API + CLI
scripts/                   核心脚本（sentence_repair.py、seq_contour_predictor.py 等）
dataset/                   模型与统计资产（见 dataset/README.md）
examples/quickstart.py     调用示例
requirements.txt           依赖
LICENSE                    许可证
```

研究记录与逐项实测数据保留在开发仓库中（`FINDINGS_*.md`、`SESSION_STATE.md`），不在此发布包内。

## License

- **代码**：MIT（见 [LICENSE](LICENSE)）。
- **JVS 派生资产**（`dataset/` 下的模板、风格向量、模型等）：遵循 JVS 语料的
  **CC-BY-SA 4.0**，再分发时请署名并以相同方式共享（见 [dataset/README.md](dataset/README.md)）。

## 致谢

- WORLD（Morise 等）— 声码/分析
- pyopenjtalk / OpenJTalk — 日语 G2P 与重音词典
- JVS Corpus — 100 人日语朗读语料
- ESPnet（BigVGAN 实验路径）、Seed-VC（BigVGAN 权重来源）
- pyworld, praat-parselmouth, librosa, soundfile, numpy
