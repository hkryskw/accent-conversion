#!/usr/bin/env bash
# Environment probe. Run: wsl -d Ubuntu-22.04 --exec bash /mnt/d/.../_probe_env.sh
set -u
AC=/mnt/d/自研模型/accent-conversion
cd "$AC" || exit 1

echo "=== pwd / user ==="
pwd; whoami

echo
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

echo
echo "=== ac-env ==="
/root/ac-env/bin/python - <<'PY'
import sys
print("python", sys.version.split()[0])
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda", torch.version.cuda, "cap", torch.cuda.get_device_capability(0))
for m in ("numpy", "scipy", "soundfile", "librosa", "pyworld", "pyopenjtalk", "parselmouth"):
    try:
        mod = __import__(m)
        print(f"  {m:12}", getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(f"  {m:12} MISSING ({type(e).__name__}: {e})")
PY

echo
echo "=== key files ==="
for f in dataset/ctc/ctc_testaudio.pt dataset/ctc/ctc_model_aug.pt dataset/ctc/phone_lm.pkl \
         dataset/f0_stats.json dataset/prosody_model/vocab.json dataset/prosody_model/meta.json \
         dataset/prosody_model/dur.joblib dataset/prosody_model/f0.joblib dataset/speakers.parquet \
         checkpoints/mel_mean.npy checkpoints/mel_std.npy; do
  if [ -e "$f" ]; then
    printf '  OK    %-40s %s\n' "$f" "$(stat -c %s "$f")"
  else
    printf '  MISS  %-40s\n' "$f"
  fi
done

echo
echo "=== seed-vc ==="
ls -d /mnt/d/自研模型/seed-vc 2>&1
ls /mnt/d/自研模型/seed-vc/inference_v2.py 2>&1

echo
echo "=== espnet tts model ==="
ls /mnt/d/自研模型/espnet_models 2>&1 | head

echo
echo "=== test-audio ==="
ls /mnt/d/自研模型/test-audio/*.wav 2>&1 | head -20

echo
echo "=== ffmpeg / rubberband ==="
which ffmpeg 2>&1
ffmpeg -hide_banner -filters 2>/dev/null | grep -i rubberband || echo "  (no rubberband filter)"

echo
echo "=== edge-tts ==="
/root/ac-env/bin/python -c "import edge_tts; print('edge_tts ok')" 2>&1

echo
echo "=== test_inbox contents ==="
ls -la test_inbox 2>&1
