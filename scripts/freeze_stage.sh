#!/bin/bash
# Freeze the current working state so we can always come back to it.
set -u
AC=/mnt/d/自研模型/accent-conversion
STAMP=$(date +%Y%m%d_%H%M)
DEST=$AC/checkpoints/stage_$STAMP
mkdir -p "$DEST/scripts" "$DEST/reports" "$DEST/models"

echo "=== freezing to $DEST ==="
cp -v "$AC"/scripts/*.py "$AC"/scripts/*.sh "$DEST/scripts/" 2>/dev/null | tail -3
cp -v "$AC"/README.md "$DEST/" 2>/dev/null
cp -v "$AC"/baseline_outputs/*.md "$AC"/baseline_outputs/*.json "$DEST/reports/" 2>/dev/null | tail -3
cp -v "$AC"/dataset/README.md "$DEST/reports/dataset_README.md" 2>/dev/null
cp -v "$AC"/dataset/pairs.parquet "$AC"/dataset/speakers.parquet "$DEST/models/" 2>/dev/null
cp -rv "$AC"/dataset/prosody_model "$DEST/models/" 2>/dev/null | tail -2
cp -v "$AC"/checkpoints/ja_accent_v1/*.pth "$DEST/models/" 2>/dev/null
cp -v "$AC"/my_shadowing_16k/transcripts.json "$AC"/my_shadowing_16k/word_timings.json \
      "$AC"/my_shadowing_16k/alignment.json "$AC"/my_shadowing_16k/mapping.json "$DEST/" 2>/dev/null

cat > "$DEST/STATE.md" <<'EOF'
# 阶段快照

## 当前推荐链路（阶段二开工前）
1. Seed-VC V2, `convert_style=False`, 音色参考 = 学习者本人录音（**先 VC，不要在 VC 前压缩音频**）
2. `ffmpeg rubberband` 后置变速到预测总时长
3. F0：`--f0-base observed --alpha 0.7 --contour-smooth`（形状转移、不抬音高、不压音域）
4. 对齐：音素级序列对齐 + 连续覆盖整句（已修掉 きくりょう / みだよ 类错位）

## 已验证结论
- 变速顺序 > 变速算法：先压缩再 VC 会换词（給料→企業），先 VC 再 rubberband 可保住
- similarity-cfg-rate 提高不会提升 cos（0.667→0.660），反而压低 F0
- LTAS 频谱匹配对 cos 无影响（0.6178→0.6194）
- 说话人微调能把 cos 提到 0.80，但 F0 掉 0.11（"像你"与"改口音"互斥）
- 回归韵律头的 F0 摆幅只有真人 1/3，直接 α=0.7 强制会压掉音域上沿（"断气"感）
- ASR 的 CER 对韵律/时长错位不敏感，不能作为唯一验收指标

## 回滚方式
脚本、报告、模型、转写都在本目录；把 `scripts/` 覆盖回 `accent-conversion/scripts/` 即可回到该状态。
EOF

echo "=== manifest ==="
find "$DEST" -type f | sed "s|$DEST/||" | sort | head -60
echo "..."
echo "files: $(find "$DEST" -type f | wc -l)   size: $(du -sh "$DEST" | cut -f1)"
echo "CHECKPOINT=$DEST"
