#!/bin/bash
# pyopenjtalk needs Python.h: install python3-dev then rebuild.
set -u
export DEBIAN_FRONTEND=noninteractive
echo "[1] python3-dev"
apt-get install -y -qq python3-dev || echo "PYDEV_FAIL"
ls -la /usr/include/python3.10/Python.h 2>/dev/null || echo "NO_PYTHON_H"

echo "[2] rebuild pyopenjtalk (this takes a few minutes: open_jtalk C++ build)"
/root/ac-env/bin/python -m pip install --no-cache-dir --no-build-isolation pyopenjtalk 2>&1 | tail -25

echo "[3] smoke"
/root/ac-env/bin/python - <<'EOF'
try:
    import pyopenjtalk
    print("version:", getattr(pyopenjtalk, "__version__", "?"))
    t = "また、東寺のように、五大明王と呼ばれる、主要な明王の中央に配されることも多い。"
    print("g2p:", pyopenjtalk.g2p(t))
    print("kana:", pyopenjtalk.g2p(t, kana=True))
    fc = pyopenjtalk.extract_fullcontext(t)
    print("n_fullcontext:", len(fc))
    print("label0:", fc[0][:150])
    print("SMOKE_OK")
except Exception:
    import traceback; traceback.print_exc(); print("SMOKE_FAIL")
EOF
