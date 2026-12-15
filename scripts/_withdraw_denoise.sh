#!/usr/bin/env bash
# Withdraw every denoising experiment (gate / spectral subtraction / Wiener / silence edit).
# Nothing here was ever referenced by the production chain; this is tidying, not a rollback.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p _withdrawn_denoise/samples _withdrawn_denoise/scripts

for d in samples/AB_gate samples/AB_gate2 samples/AB_gate3 \
         samples/AB_denoise samples/AB_denoise2 samples/AB_denoise3 \
         samples/AB_denoise4 samples/AB_denoise5 samples/AB_silence; do
  [ -d "$d" ] && mv "$d" _withdrawn_denoise/samples/ && echo "  moved $d"
done

for f in scripts/denoise.py scripts/spectral_denoise.py scripts/silence_edit.py \
         scripts/_build_gate_ab.sh scripts/_build_gate_norm_ab.sh \
         scripts/_build_gate50_ab.sh scripts/_test_lookahead_gate.sh \
         scripts/_build_denoise_ab.sh scripts/_build_wiener_ab.sh \
         scripts/_build_wiener2_ab.sh scripts/_build_wiener3_ab.sh \
         scripts/_build_silence_ab.sh scripts/_build_optimal_silence.py \
         scripts/_build_gap_attenuate.py scripts/_diag_wiener.py \
         scripts/_show_silence_compare.sh; do
  [ -f "$f" ] && mv "$f" _withdrawn_denoise/scripts/ && echo "  moved $f"
done

cat > _withdrawn_denoise/README.txt <<'TXT'
降噪实验（音门 / 谱减 / Wiener / 静音编辑）于 2026-12-14 全部撤回。

用户结论：不做任何降噪。
生产链路从未引用这些脚本（grep 已确认 sentence_repair / process_inbox /
sentence_standard / seq_contour_predictor / accent_report 均无引用）。

保留仅为可追溯，不要重新启用。
理由记录见 FINDINGS_20261214.md §24。
TXT

echo
echo "=== samples ==="
ls _withdrawn_denoise/samples/
echo "=== scripts ==="
ls _withdrawn_denoise/scripts/
