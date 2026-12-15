#!/usr/bin/env bash
# Generate a single markdown snapshot of the CURRENT production source, for an external
# reviewer. Regenerated from disk so it cannot drift from reality.
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1
OUT="CODE_SNAPSHOT_FOR_GEMINI.md"

PREAMBLE=$(cat <<'EOF'
# 代码快照：日语发音纠错系统（当前在用部分）

> 本文件由脚本从磁盘自动生成，内容与 `D:\自研模型\accent-conversion\scripts\` 一致。
> 配套阅读：`REPORT_FOR_REVIEW_20261214.md`（结论与待评审问题）、
> `FINDINGS_20261214.md`（逐项实测记录）、`SESSION_STATE.md`（环境与坑）。
>
> **重要**：这个仓库有约 170 个脚本，其中**大部分是失败路线的遗留实验**。
> 本快照只收录**当前实际参与生产链路**的代码。明确废弃的部分见 §0.2，
> 请**不要**基于那些文件给建议。

---

## 0.1 当前生产链路

```
录音 (wav/m4a/任意采样率)
  → jvs_prosody.prepare_learner_audio   任意格式 → 16k 单声道，RMS 归一到 -25 dBFS
  → phase2_mora.detect                  整句 g2p 一次，与 ASR 词做序列比对，找多读/漏读
  → align_phones.align                  CTC 强制对齐，得到逐音素时间边界
  → mora_report.analyze                 逐拍时长检测（类型分层归一 + 低置信降级）
  → accent_nucleus.words                单词级重音核（OpenJTalk NJD acc）
  → sentence_standard.judge             句子级重音：逐拍 F0 轮廓与母语模板求相关 r
  → local_repair.repair                 音素层局部手术（只替换错词，其余波形逐样本不动）
  → sentence_repair.repair              句子级音调修复（WORLD，只改 F0，叠加平滑偏移）
  → 复检：重新跑 sentence_standard / mora_report 证明改好了
```

## 0.2 明确废弃、不要使用的文件

| 文件/目录 | 状态 |
|---|---|
| `train_fs2*.py`, `checkpoints/fs2*.pt`, `checkpoints/fs2v2*.pt` | 自研 FastSpeech2 三版**全部不可懂**（mel L1 达标但 CER 1.0）。不要重启 |
| `checkpoints/pwg_jvs/`, `prep_pwg_data.py` | 24 kHz PWG 声码器，已停用 |
| `accent_lexicon.py`, `accent_nucleus2.py`, `fix_1_and_3.py`, `work_1_and_3.py` | 旧 HTS `A` 字段方案，**已证伪**（A 字段无重音区分性） |
| `final_pipeline.py`, `mora_repair.py`, `pitch_transfer_v2.py`, `bridge_batch.py` 等 | 早期全句 TTS + 跨句参考路线，已被局部手术取代 |
| `dataset/ctc/ctc_model_d1.pt` 等 | 早期对齐器实验，生产只用 `ctc_testaudio.pt`（会话适配）/ `ctc_model_aug.pt`（通用） |

## 0.3 现有模型产物的真实用途与局限

| 产物 | 用途 | 局限 |
|---|---|---|
| `dataset/ctc/ctc_testaudio.pt` | **会话适配后的对齐器**（使用者 7 句微调），PER 0.000–0.013 | 换设备/会话必须重跑 `adapt_session.py`，否则 PER 退化到 0.14–0.45 |
| `dataset/ctc/ctc_model_aug.pt` | 通用对齐器（CMVN + 增强） | 未适配时用这个 |
| `dataset/jvs_sentence_std_100.npz` | 100 句母语中位 F0 轮廓模板 | 只覆盖 JVS parallel100，**不能用于任意句子** |
| `dataset/jvs_contours_all100.npz` | 9792 条原始母语轮廓 | 可重算任意阈值 |
| `dataset/prosody_model/` | text→(逐音素时长, F0) 的 HGB 模型 | **重音不可用**：对最小对立体只差 1.04 半音，自身误差 1.72 半音，信号小于噪声。仅用于「整句总时长预测」 |
| `dataset/f0_stats.json` | 逐说话人 log-F0 统计 | 用于音高统计归一 |

---

## 0.4 如何运行

```bash
cd /mnt/d/自研模型/accent-conversion

# 回归测试（应全 PASS）
/root/ac-env/bin/python scripts/test_phase2_mora.py
/root/ac-env/bin/python scripts/test_accent_nucleus.py
/root/ac-env/bin/python scripts/tempo_align.py --self-test

# 主流程（--only 可只跑一个文件）
/root/ac-env/bin/python scripts/process_inbox.py --only "<文件名片段>"

# 句子级重音判定
/root/ac-env/bin/python scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_003 --wav <录音.wav>

# 句子级音调修复
/root/ac-env/bin/python scripts/sentence_repair.py \
    --wav <录音.wav> --utt VOICEACTRESS100_003 --mode offset
```

环境：WSL `Ubuntu-22.04`；`/root/ac-env`（torch 2.14.1+cu126、pyworld、pyopenjtalk 0.4.1、
parselmouth）；ASR 用 `/root/mlenv`（faster-whisper large-v3）；TTS 用 `/root/espnet-env`。

---

# 源码

EOF
)

emit_section() {
  local title="$1"; shift
  printf '\n## %s\n\n' "$title" >> "$OUT"
  for f in "$@"; do
    local src=""
    if [ -f "scripts/$f" ]; then
      src="scripts/$f"
    elif [ -f "$f" ]; then
      src="$f"            # a few modules live at the project root
    fi
    if [ -z "$src" ]; then
      printf '> (missing: %s)\n\n' "$f" >> "$OUT"
      continue
    fi
    printf '### `%s`\n\n```python\n' "$src" >> "$OUT"
    cat "$src" >> "$OUT"
    printf '\n```\n\n' >> "$OUT"
  done
}

printf '%s' "$PREAMBLE" > "$OUT"

emit_section "1. 主流程" process_inbox.py

emit_section "2. 音素层：检测与对齐" \
  phase2_mora.py align_phones.py prosody_features.py

emit_section "3. 时长检测" mora_report.py mora_check_strict.py p5_edit.py

emit_section "4. 单词级重音" accent_nucleus.py accent_report.py accent_detect.py

emit_section "5. 句子级重音" sentence_standard.py jvs_prosody.py native_percentile.py \
  jvs_reference_ladder.py compare_takes.py show_target_contour.py list_standard_sentences.py

emit_section "6. 修复" sentence_repair.py local_repair.py symbolic_f0.py core_engine.py

emit_section "7. 基础设施" level_norm.py tempo_align.py pitch_transfer.py train_ctc.py \
  adapt_session.py clause_split.py asr_words_cli.py

emit_section "8. 测试与标定" test_phase2_mora.py test_accent_nucleus.py \
  calibrate_sentence_standard.py evaluate_sentence_rules.py overnight_expand_templates.py

{
  printf '\n---\n\n# 附录 A：源码文件清单（行数）\n\n'
  printf '| 文件 | 行数 |\n|---|---|\n'
  for f in process_inbox.py phase2_mora.py align_phones.py prosody_features.py \
           mora_report.py mora_check_strict.py p5_edit.py accent_nucleus.py \
           accent_report.py accent_detect.py sentence_standard.py jvs_prosody.py \
           native_percentile.py jvs_reference_ladder.py compare_takes.py \
           show_target_contour.py list_standard_sentences.py sentence_repair.py \
           local_repair.py symbolic_f0.py core_engine.py level_norm.py tempo_align.py \
           pitch_transfer.py train_ctc.py adapt_session.py clause_split.py \
           asr_words_cli.py test_phase2_mora.py test_accent_nucleus.py \
           calibrate_sentence_standard.py evaluate_sentence_rules.py \
           overnight_expand_templates.py; do
    if [ -f "scripts/$f" ]; then printf '| `scripts/%s` | %s |\n' "$f" "$(wc -l < "scripts/$f")"
    elif [ -f "$f" ]; then printf '| `%s` （项目根目录） | %s |\n' "$f" "$(wc -l < "$f")"
    fi
  done

  printf '\n# 附录 B：模型产物清单（尺寸）\n\n'
  printf '| 路径 | 尺寸 | 角色 |\n|---|---|---|\n'
  add_row() {  # path, role -- byte-accurate: du misreports tiny files on this 9p mount
    [ -e "$1" ] || return 0
    local b; b=$(wc -c < "$1")
    local h
    if [ "$b" -ge 1048576 ]; then h="$((b / 1048576))M"
    elif [ "$b" -ge 1024 ]; then h="$((b / 1024))K"
    else h="${b}B"
    fi
    printf '| `%s` | %s | %s |\n' "$1" "$h" "$2"
  }
  add_row "dataset/ctc/ctc_testaudio.pt"        "★会话适配对齐器（生产用这个）"
  add_row "dataset/ctc/ctc_model_aug.pt"        "通用对齐器（未适配时用）"
  add_row "dataset/ctc/ctc_model.pt"            "早期对齐器（已弃用）"
  add_row "dataset/ctc/phone_lm.pkl"            "音素 3-gram 语言模型"
  add_row "dataset/jvs_sentence_std_100.npz"    "★100 句母语中位 F0 模板"
  add_row "dataset/jvs_sentence_std_100.json"   "每句拍数/母语者数/共识降点"
  add_row "dataset/jvs_contours_all100.npz"     "9792 条原始母语轮廓（可重算阈值）"
  add_row "dataset/prosody_model/dur.joblib"    "时长预测器（HGB）"
  add_row "dataset/prosody_model/f0.joblib"     "F0 预测器（HGB，重音不可用）"
  add_row "dataset/prosody_model/vocab.json"    "上述模型的类别词表"
  add_row "dataset/prosody_model/meta.json"     "上述模型的特征列与验证指标"
  add_row "dataset/pairs.parquet"               "韵律模型训练特征表（逐音素）"
  add_row "dataset/speakers.parquet"            "逐说话人统计量"
  add_row "dataset/f0_stats.json"               "逐说话人 log-F0 均值/标准差"
  add_row "checkpoints/mel_mean.npy"            "mel 归一化统计（声码器用）"
  add_row "checkpoints/mel_std.npy"             "同上"
  add_row "checkpoints/fs2_joint.pt"            "废弃：自研 FS2（CER 1.0）"
  add_row "checkpoints/fs2v2_jvs.pt"            "废弃：自研 FS2 v2"
  add_row "checkpoints/fs2v2_user.pt"           "废弃：自研 FS2 v2"

  printf '\n> 尺寸为字节精确值（`wc -c`）。该仓库位于 9p 挂载（`/mnt/d`），'
  printf '`du` 对极小文件会误报 0 字节，不可用。\n'
} >> "$OUT"

echo "wrote $OUT"
wc -l "$OUT"
wc -c "$OUT"
