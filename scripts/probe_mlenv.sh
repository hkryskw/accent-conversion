#!/bin/bash
echo "=== asr model dir ==="
ls -la /root/models/faster-whisper-large-v3
echo "=== mlenv versions ==="
/root/mlenv/bin/python - <<'EOF'
import faster_whisper, ctranslate2, transformers, torch
print("faster_whisper", faster_whisper.__version__)
print("ctranslate2", ctranslate2.__version__)
print("transformers", transformers.__version__)
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
EOF
