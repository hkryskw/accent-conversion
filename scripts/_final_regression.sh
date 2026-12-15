#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
echo "=== compile ==="
/root/ac-env/bin/python -m py_compile scripts/*.py && echo COMPILE_OK
echo "=== regression ==="
/root/ac-env/bin/python scripts/test_phase2_mora.py 2>&1 | tail -2
/root/ac-env/bin/python scripts/test_accent_nucleus.py 2>&1 | tail -2
/root/ac-env/bin/python scripts/tempo_align.py --self-test 2>&1 | tail -2
echo "=== 原模型完整性（process_inbox 依赖）==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import sys
sys.path.insert(0, "scripts")
from pitch_transfer import load_predictors
vocab, meta, dur, f0, spk = load_predictors()
print("  cats      :", meta["cats"])
print("  f0 MAE    :", meta["f0_val_mae_st"], "st")
print("  utt MAPE  :", meta["utt_total_mape"])
import os
p = "dataset/prosody_model_acc/meta.json"
print("  acc model :", "exists" if os.path.exists(p) else "missing")
PY
