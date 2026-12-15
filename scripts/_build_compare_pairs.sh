#!/usr/bin/env bash
# Build listening pairs from takes with KNOWN, LARGE accent errors.
# まえにすすんでください was already close to standard (r 0.555 -> 0.863 was mostly pitch
# shape, hard to hear). These takes have much bigger deviations, so the repair should be
# audible. All are the user's own recordings, all use the NATIVE median template (tier 2),
# so the before/after difference isolates the repair itself.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
OUT="samples/AB_compare"
mkdir -p "$OUT"

run_one () {  # tag, wav, utt
  local tag="$1" wav="$2" utt="$3"
  if [ ! -f "$wav" ]; then echo "  SKIP $tag (missing)"; return; fi
  cp -f "$wav" "$OUT/${tag}_before.wav"
  /root/ac-env/bin/python -u scripts/sentence_repair.py \
      --wav "$wav" --utt "$utt" --engine world --tempo-native \
      --out "$OUT/${tag}_after.wav" 2>&1 \
    | grep -E '"r_before"|"r_after"|"applied"|"after_s"|"ratio_before"' \
    | sed "s/^/  ${tag} /"
  echo
}

run_one "003_take1" "samples/VOICEACTRESS100_003_standard_take1.wav" VOICEACTRESS100_003
run_one "003_flat"  "samples/VOICEACTRESS100_003_flat_take1.wav"     VOICEACTRESS100_003
run_one "006_take1" "samples/VOICEACTRESS100_006_standard_take1.wav" VOICEACTRESS100_006

echo "=== 汇总 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import glob, json, os
import numpy as np, soundfile as sf
db = json.load(open("dataset/jvs_sentence_duration.json", encoding="utf-8"))
print(f"  {'tag':12} {'before':>8} {'after':>8} {'母语时长':>9} {'before/母语':>11}")
for b in sorted(glob.glob("samples/AB_compare/*_before.wav")):
    tag = os.path.basename(b).replace("_before.wav", "")
    a = b.replace("_before", "_after")
    if not os.path.exists(a):
        continue
    utt = "VOICEACTRESS100_003" if tag.startswith("003") else "VOICEACTRESS100_006"
    base = db[utt]["median_s"]
    db_ = sf.info(b).duration
    da = sf.info(a).duration
    print(f"  {tag:12} {db_:7.2f}s {da:7.2f}s {base:8.2f}s {db_/base:10.2f}x")
PY
