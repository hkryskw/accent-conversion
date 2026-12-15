#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
"$VPY" - <<'EOF'
from espnet_model_zoo.downloader import ModelDownloader
d = ModelDownloader()
info = d.query("kan-bayashi/jsut_fastspeech2")
print("keys:", sorted(info.keys())[:20])
for k in ("name", "url", "vocoder_url", "vocoder_tag", "train_config", "model_path"):
    if k in info:
        print(f"  {k}: {info[k]}")
EOF
