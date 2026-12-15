#!/usr/bin/env python3
"""Why is the amplitude bound showing as n/a? Inspect the JSON entry directly."""
import json
import os

AC = "/mnt/d/自研模型/accent-conversion"
p = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
m = json.load(open(p, encoding="utf-8"))
print("top keys:", sorted(m.keys()))
u = "VOICEACTRESS100_003"
e = m["sentences"][u]
print(f"\n{u} keys:", sorted(e.keys()))
print("downsteps        :", e.get("downsteps"))
print("downstep_bounds  :", e.get("downstep_bounds"))
print("downstep_pos_bounds:", e.get("downstep_pos_bounds"))

n_have = sum(1 for k, v in m["sentences"].items() if v.get("downstep_bounds"))
print(f"\n有 downstep_bounds 的句子数: {n_have}/{len(m['sentences'])}")
