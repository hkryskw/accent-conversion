#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
echo "=== compile ==="
/root/ac-env/bin/python -m py_compile scripts/psola.py scripts/sentence_repair.py \
  && echo COMPILE_OK
echo "=== default engine ==="
grep -n 'choices=\["world", "psola"\]' scripts/sentence_repair.py
grep -n 'engine="world"' scripts/sentence_repair.py
echo "=== refine default ==="
grep -n 'refine=False' scripts/psola.py | head -2
echo "=== regression ==="
/root/ac-env/bin/python scripts/test_accent_nucleus.py 2>&1 | tail -2
/root/ac-env/bin/python scripts/test_phase2_mora.py 2>&1 | tail -2
