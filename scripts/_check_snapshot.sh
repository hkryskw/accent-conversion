#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
echo "=== 'missing' lines ==="
grep -n 'missing:' CODE_SNAPSHOT_FOR_GEMINI.md
echo
echo "=== which referenced files are absent from disk ==="
for f in process_inbox phase2_mora align_phones prosody_features mora_report \
         mora_check_strict p5_edit accent_nucleus accent_report accent_detect \
         sentence_standard jvs_prosody native_percentile jvs_reference_ladder \
         compare_takes show_target_contour list_standard_sentences sentence_repair \
         local_repair symbolic_f0 core_engine level_norm tempo_align pitch_transfer \
         train_ctc adapt_session clause_split asr_words_cli test_phase2_mora \
         test_accent_nucleus calibrate_sentence_standard evaluate_sentence_rules \
         overnight_expand_templates; do
  if [ ! -f "scripts/$f.py" ]; then
    echo "  ABSENT: $f.py"
  fi
done
