#!/bin/bash
set -u
LOG=/mnt/d/自研模型/accent-conversion/scripts/setup_v2.log
exec > >(tee -a "$LOG") 2>&1
echo "=== V2 DEPS $(date -Is) ==="
PY=/root/ac-env/bin/python

$PY -m pip install accelerate matplotlib pydub || echo "BASE_PARTIAL"

echo "[dac] descript-audio-codec (no-deps to protect torch)"
$PY -m pip install --no-deps descript-audio-codec || echo "DAC_INSTALL_FAIL"

echo "[dac] extra deps dac may need at import time"
$PY -m pip install argbind pyloudnorm --no-deps || true

echo "=== import tests ==="
$PY - <<'EOF'
import importlib, traceback
mods = ["accelerate", "matplotlib", "pydub", "dac", "hydra", "omegaconf",
        "einops", "transformers", "librosa", "soundfile", "torch", "torchaudio"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"OK   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"FAIL {m}: {type(e).__name__}: {e}")
EOF

echo "=== V2 wrapper smoke import (no weights) ==="
cd /mnt/d/自研模型/seed-vc
$PY - <<'EOF'
import yaml, traceback
from hydra.utils import instantiate
from omegaconf import DictConfig
try:
    cfg = DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml", "r")))
    print("config parsed OK")
    w = instantiate(cfg)
    print("instantiate OK", type(w).__name__)
    n = sum(p.numel() for p in w.parameters())
    print("params_M", round(n / 1e6, 1))
except Exception:
    traceback.print_exc()
EOF
echo "=== END $(date -Is) ==="
