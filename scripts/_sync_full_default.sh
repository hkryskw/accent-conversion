#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion || exit 1
rsync -a --exclude '__pycache__' scripts/ release/scripts/
cp accent_api.py README.md release/
bash scripts/_final_regression.sh > /tmp/reg_full.log 2>&1
tail -n 14 /tmp/reg_full.log
cd release
/root/ac-env/bin/python -u accent_api.py repair --wav ../samples/rec17/rec17.wav \
  --text "心からの自信が満ちた" --out /tmp/rel_full.wav --json /tmp/rel_full.json \
  > /tmp/rel_full.log 2>&1
/root/ac-env/bin/python - <<'PY'
import json
d = json.load(open("/tmp/rel_full.json", encoding="utf-8"))
print("release full:", "r", round(d["r_before"],3), "->", round(d["r_after"],3),
      "| engine", d["engine"], "| strength", d["strength"],
      "| cap", d["max_shift_st"], "| dur", d["final_dur_s"])
PY
echo SYNC_REGRESSION_SMOKE_DONE
