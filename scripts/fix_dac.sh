#!/bin/bash
# Resolve audiotools import chain for dac (V2's length_regulator needs VectorQuantize only)
set -u
PY=/root/ac-env/bin/python
$PY -m pip install --no-deps audiotools && echo "AUDIOTOOLS_INSTALLED"

for i in $(seq 1 12); do
  out=$($PY -c "import audiotools" 2>&1)
  if [ $? -eq 0 ]; then echo "AUDIOTOOLS_IMPORT_OK after $i rounds"; break; fi
  missing=$(echo "$out" | grep -oP "No module named '\K[^']+" | head -1)
  echo "round $i missing: ${missing:-none} | $(echo "$out" | tail -1)"
  if [ -z "$missing" ]; then echo "UNRESOLVED_ERROR"; echo "$out" | tail -5; break; fi
  case "$missing" in
    audiotools.*) echo "submodule missing only: $missing"; break ;;
  esac
  $PY -m pip install --no-deps "$missing" >/dev/null 2>&1 || $PY -m pip install "$missing" >/dev/null 2>&1 || { echo "INSTALL_FAIL $missing"; break; }
done

echo "=== import chain test ==="
$PY - <<'EOF'
for m in ("audiotools", "dac", "dac.nn.quantize"):
    try:
        __import__(m)
        print("OK  ", m)
    except Exception as e:
        print("FAIL", m, type(e).__name__, e)
EOF
echo "=== torch intact? ==="
$PY -c "import torch;print(torch.__version__, torch.cuda.is_available())"
