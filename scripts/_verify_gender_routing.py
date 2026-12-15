#!/usr/bin/env python3
"""Verify gender routing picks the right template DB and the right voice class."""
import sys

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
from sentence_standard import detect_gender, load_db  # noqa: E402

for g in (None, "female", "male"):
    t, m = load_db(g)
    print(f"  load_db({str(g):8}) -> {len(t):3d} 句, threshold={m.get('threshold')}, "
          f"gender={m.get('gender')}")

print()
for p in ("samples/colleague2/take2.wav",
          "samples/colleague/test-test.wav",
          "samples/VOICEACTRESS100_003_standard_take3.wav"):
    name = p.split("/")[-1]
    print(f"  {name:46} -> {detect_gender(p)}")
