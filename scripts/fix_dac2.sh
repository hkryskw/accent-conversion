#!/bin/bash
set -u
PY=/root/ac-env/bin/python
$PY -m pip install --no-deps "git+https://github.com/descriptinc/audiotools" 2>&1 | tail -4
for i in $(seq 1 10); do
  out=$($PY -c "import audiotools" 2>&1)
  if [ $? -eq 0 ]; then echo "AUDIOTOOLS_OK after $i rounds"; break; fi
  missing=$(echo "$out" | grep -oP "No module named '\K[^']+" | head -1)
  echo "round $i missing: ${missing:-none} | $(echo "$out" | tail -1)"
  [ -z "$missing" ] && break
  case "$missing" in audiotools*) break ;; esac
  $PY -m pip install --no-deps "$missing" >/dev/null 2>&1 || $PY -m pip install "$missing" >/dev/null 2>&1 || break
done
echo "=== chain ==="
$PY - <<'EOF'
for m in ("audiotools", "dac", "dac.nn.quantize"):
    try:
        __import__(m); print("OK  ", m)
    except Exception as e:
        print("FAIL", m, type(e).__name__, e)
EOF
$PY -c "import torch;print('torch', torch.__version__, torch.cuda.is_available())"
