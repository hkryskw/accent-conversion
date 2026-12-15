#!/bin/bash
set -u
PY=/root/ac-env/bin/python
$PY -m pip install --no-deps flatten-dict julius ffmpy importlib-resources rich markdown-it-py \
  mdurl 2>&1 | tail -3
for i in $(seq 1 10); do
  out=$($PY -c "import audiotools" 2>&1)
  if [ $? -eq 0 ]; then echo "AUDIOTOOLS_OK"; break; fi
  missing=$(echo "$out" | grep -oP "No module named '\K[^']+" | head -1)
  echo "missing: ${missing:-none}"
  [ -z "$missing" ] && { echo "$out" | tail -3; break; }
  pkg="$missing"
  [ "$missing" = "markdown_it" ] && pkg="markdown-it-py"
  $PY -m pip install --no-deps "$pkg" >/dev/null 2>&1 || $PY -m pip install "$pkg" >/dev/null 2>&1 || { echo "INSTALL_FAIL $pkg"; break; }
done
$PY - <<'EOF'
for m in ("audiotools", "dac", "dac.nn.quantize"):
    try:
        __import__(m); print("OK  ", m)
    except Exception as e:
        print("FAIL", m, type(e).__name__, e)
EOF
