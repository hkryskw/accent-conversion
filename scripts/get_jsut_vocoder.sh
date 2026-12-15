#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
echo "=== install espnet_model_zoo ==="
"$VPY" -m pip install -q "espnet_model_zoo" 2>&1 | tail -3
echo "=== searching for a jsut vocoder ==="
"$VPY" - <<'EOF'
try:
    from espnet_model_zoo.downloader import ModelDownloader
    d = ModelDownloader()
    names = [m for m in d.query() if "jsut" in m.lower()]
    print("jsut entries:", names[:20])
    voc = [m for m in names if "parallel_wavegan" in m.lower() or "pwg" in m.lower()]
    print("vocoders:", voc[:10])
except Exception as e:
    import traceback; traceback.print_exc()
EOF
