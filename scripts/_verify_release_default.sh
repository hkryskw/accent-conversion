#!/bin/bash
cd /mnt/d/自研模型/accent-conversion/release || exit 1
/root/ac-env/bin/python -u accent_api.py repair --wav ../samples/rec17/rec17.wav \
  --text "心からの自信が満ちた" --out /tmp/rel_psola.wav --json /tmp/rel_psola.json >/dev/null 2>&1
/root/ac-env/bin/python - <<'PY'
import json
d = json.load(open("/tmp/rel_psola.json", encoding="utf-8"))
print("r", d["r_before"], "->", d["r_after"], "| engine", d.get("engine"),
      "| style", d.get("style", {}).get("matched"))
PY
