#!/bin/bash
set -u
PY=/root/ac-env/bin/python

echo "=== attempt A: standard isolated build ==="
$PY -m pip install --no-cache-dir pyopenjtalk 2>&1 | tail -6

if $PY -c "import pyopenjtalk" 2>/dev/null; then
  echo "A_OK"
else
  echo "=== attempt B: prebuilt fork ==="
  $PY -m pip install --no-cache-dir pyopenjtalk-prebuilt 2>&1 | tail -6
fi

echo "=== smoke ==="
$PY - <<'EOF'
try:
    import pyopenjtalk
    print("module:", pyopenjtalk.__file__)
    print("version:", getattr(pyopenjtalk, "__version__", "?"))
    t = "また、東寺のように、五大明王と呼ばれる、主要な明王の中央に配されることも多い。"
    print("g2p     :", pyopenjtalk.g2p(t))
    print("kana    :", pyopenjtalk.g2p(t, kana=True))
    print("accent  :", pyopenjtalk.extract_fullcontext(t)[1][:160])
    print("SMOKE_OK")
except Exception:
    import traceback; traceback.print_exc(); print("SMOKE_FAIL")
EOF
