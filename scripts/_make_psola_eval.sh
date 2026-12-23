#!/bin/bash
cd /mnt/d/自研模型/accent-conversion || exit 1
cp scripts/_eval_s01_s10.py scripts/_eval_s01_s10_psola.py
/root/ac-env/bin/python - <<'PY'
p = "/mnt/d/自研模型/accent-conversion/scripts/_eval_s01_s10_psola.py"
s = open(p, encoding="utf-8").read()
s = s.replace("samples/eval_s01_s10", "samples/eval_s01_s10_psola")
s = s.replace('engine="world"', 'engine="psola"')
open(p, "w", encoding="utf-8").write(s)
print("patched")
PY
grep -n 'engine=' scripts/_eval_s01_s10_psola.py | head -4
