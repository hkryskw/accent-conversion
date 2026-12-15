#!/usr/bin/env python3
"""Sanity-check the mora grouping before spending another training run on it.

The probe has already burned two runs on grouping bugs; verify the invariants directly:
  橋 -> 2 morae (+ pauses), こころが -> 4, and the 100 parallel sentences should mostly
  match the template mora count exactly (that is the length check the evaluator relies on).
"""
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from probe_mora_seq import text_morae  # noqa: E402
import jvs_prosody as jp  # noqa: E402

print("=== 单词 ===")
for w in ("橋", "箸", "雨", "飴", "花", "鼻", "こころ", "たまご", "いもうと"):
    morae, per_phone = text_morae(w)
    if morae is None:
        print(f"  {w}: FAILED")
        continue
    print(f"  {w:6} morae={[m.get('vowel') for m in morae]}  "
          f"kinds={[m['kind'] for m in morae]}  phones={len(per_phone)}")

print("\n=== 100 句 parallel：拍数是否与模板一致 ===")
import numpy as np
tdb = np.load(os.path.join(AC, "dataset", "jvs_sentence_std_100.npz"), allow_pickle=True)
tr = jp.transcripts()
ok = bad = failed = 0
bads = []
for u in tdb.files:
    text = tr.get(u)
    if not text:
        continue
    morae, _ = text_morae(text)
    if morae is None:
        failed += 1
        continue
    if len(morae) == len(tdb[u]):
        ok += 1
    else:
        bad += 1
        bads.append((u, len(morae), len(tdb[u])))
print(f"  match {ok} / mismatch {bad} / failed {failed}")
for b in bads[:8]:
    print(f"    {b[0]}  mine {b[1]} vs template {b[2]}")
