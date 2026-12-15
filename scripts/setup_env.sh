#!/bin/bash
# Phase 1: isolated env at /root/ac-env (NEVER touch /root/mlenv)
set -u
LOG=/mnt/d/自研模型/accent-conversion/scripts/setup_env.log
exec > >(tee -a "$LOG") 2>&1
echo "=== START $(date -Is) ==="

export PIP_NO_CACHE_DIR=0
if [ ! -x /root/ac-env/bin/python ]; then
  echo "[1] creating venv"
  python3 -m venv /root/ac-env || { echo "VENV_FAIL"; exit 2; }
else
  echo "[1] venv exists, reusing"
fi
PY=/root/ac-env/bin/python
$PY -m pip install --upgrade pip wheel setuptools || { echo "PIP_UPGRADE_FAIL"; exit 3; }

echo "[2] torch 2.14.1 cu126"
$PY -m pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1" || { echo "TORCH_FAIL"; exit 4; }

echo "[3] torchaudio 2.11.0 (no-deps, avoid torch downgrade)"
$PY -m pip install --index-url https://download.pytorch.org/whl/cu126 --no-deps "torchaudio==2.11.0" || { echo "TORCHAUDIO_FAIL"; exit 5; }

echo "[4] verify torch/torchaudio"
$PY - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
try:
    import torchaudio
    print("torchaudio", torchaudio.__version__)
    import torchaudio.compliance.kaldi as k
    f = k.fbank(torch.randn(1, 16000), num_mel_bins=80, dither=0, sample_frequency=16000)
    print("kaldi_fbank_ok", tuple(f.shape))
except Exception as e:
    print("TORCHAUDIO_IMPORT_FAIL", type(e).__name__, e)
EOF

echo "[5] common deps"
$PY -m pip install "numpy==1.26.4" "scipy==1.13.1" "librosa==0.10.2" soundfile "transformers==4.46.3" "huggingface-hub>=0.28.1" munch einops omegaconf pyyaml hydra-core gdown datasets jiwer praat-parselmouth || echo "COMMON_DEPS_PARTIAL"

echo "[6] pyopenjtalk (may build from source)"
$PY -m pip install pyopenjtalk || echo "PYOPENJTALK_FAIL_NONFATAL"

echo "[7] clone seed-vc"
cd /mnt/d/自研模型
if [ ! -d seed-vc ]; then
  git clone --depth 1 https://github.com/Plachtaa/seed-vc.git || { echo "CLONE_FAIL"; exit 6; }
else
  echo "seed-vc exists"
fi

echo "[8] final check"
$PY -c "import torch,torchaudio;assert torch.cuda.is_available();assert torch.__version__.startswith('2.14');print('PHASE_1_OK', torch.__version__, torchaudio.__version__)" && echo "PHASE1_ASSERT_PASS" || echo "PHASE1_ASSERT_FAIL"
$PY -m pip list 2>/dev/null | wc -l
echo "=== END $(date -Is) ==="
