#!/usr/bin/env bash
# Verify the female route on a REAL female native reading one of the 100 sentences.
# If the gender-matched template is right, a female native must score high against it.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_standard.py scripts/sentence_repair.py \
  && echo COMPILE_OK

# jvs002 is female in this corpus? check via the gender map instead of guessing
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import pandas as pd, os
pairs = pd.read_parquet("dataset/pairs.parquet", columns=["spk_id","gender","subset"])
g = pairs[pairs.subset=="parallel100"].drop_duplicates("spk_id").set_index("spk_id")["gender"]
fem = [s for s,v in g.items() if v=="F"][:2]
mal = [s for s,v in g.items() if v=="M"][:2]
print("  female speakers:", fem)
print("  male speakers  :", mal)
for s in fem + mal:
    p = f"/mnt/d/自研模型/jvs_ver1/jvs_ver1/{s}/parallel100/wav24kHz16bit/VOICEACTRESS100_003.wav"
    print(f"  {s}: {'exists' if os.path.exists(p) else 'MISSING'}")
PY

FEM=$(/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import pandas as pd
pairs = pd.read_parquet("dataset/pairs.parquet", columns=["spk_id","gender","subset"])
g = pairs[pairs.subset=="parallel100"].drop_duplicates("spk_id").set_index("spk_id")["gender"]
print([s for s,v in g.items() if v=="F"][0])
PY
)
echo
echo "=== 女声母语者 ($FEM) 读 003，走 tier 2 ==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check --utt VOICEACTRESS100_003 \
    --wav "/mnt/d/自研模型/jvs_ver1/jvs_ver1/$FEM/parallel100/wav24kHz16bit/VOICEACTRESS100_003.wav" \
    2>&1 | grep -E '声线|标准来源|轮廓相关系数|模板来自'
