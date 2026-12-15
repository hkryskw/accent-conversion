#!/bin/bash
# Install build toolchain then pyopenjtalk into /root/ac-env (isolated; mlenv untouched).
set -u
LOG=/mnt/d/自研模型/accent-conversion/scripts/setup_pyopenjtalk.log
exec > >(tee -a "$LOG") 2>&1
echo "=== START $(date -Is) ==="

echo "[1] apt build tools"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq || echo "APT_UPDATE_WARN"
apt-get install -y -qq build-essential cmake || echo "APT_INSTALL_FAIL"

echo "[2] versions"
cmake --version | head -1
make --version | head -1
g++ --version | head -1

echo "[3] pip install pyopenjtalk"
/root/ac-env/bin/python -m pip install --no-cache-dir pyopenjtalk || echo "PYOPENJTALK_INSTALL_FAIL"

echo "[4] import + smoke test"
/root/ac-env/bin/python - <<'EOF'
try:
    import pyopenjtalk
    print("pyopenjtalk", getattr(pyopenjtalk, "__version__", "?"))
    print("g2p:", pyopenjtalk.g2p("また、東寺のように、五大明王と呼ばれる。"))
    print("accent:", pyopenjtalk.g2p("また、東寺のように、五大明王と呼ばれる。", kana=True))
    fc = pyopenjtalk.extract_fullcontext("また、東寺のように")
    print("n_fullcontext:", len(fc))
    print("label0:", fc[0][:120])
    print("SMOKE_OK")
except Exception as e:
    import traceback; traceback.print_exc()
    print("SMOKE_FAIL")
EOF
echo "=== END $(date -Is) ==="
