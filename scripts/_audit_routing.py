#!/usr/bin/env python3
"""Audit the three-tier routing: no existing sentence may change tier.

Zero-regression requirement: all 100 JVS parallel sentences must resolve to the native
median template (threshold 0.870), short words to the dictionary, and only genuinely new
multi-word sentences to the BiGRU (threshold 0.820).
"""
import os
import sys
from collections import Counter

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from sentence_standard import is_short_word, load_db, resolve_reference  # noqa: E402

tmpl, meta = load_db()
tr = jp.transcripts()

print(f"DB sentences: {len(tmpl)}")
kinds = Counter()
wrong = []
for u in sorted(tmpl):
    text = tr.get(u)
    r = resolve_reference(u, text, tmpl, meta)
    kinds[r["kind"]] += 1
    if r["kind"] != "native":
        wrong.append((u, r["kind"], is_short_word(text) if text else None))
    elif r["threshold"] != 0.870:
        wrong.append((u, f"bad threshold {r['threshold']}", None))
print(f"  tiers: {dict(kinds)}")
print(f"  must all be 'native': {'OK' if not wrong else 'PROBLEM'}")
for w in wrong[:10]:
    print(f"    {w}")

print("\n=== 单词 -> tier 1 ===")
for w in ("橋", "箸", "雨", "飴", "こころ", "たまご", "いもうと", "はしを"):
    r = resolve_reference(None, w, tmpl, meta)
    print(f"  {w:8} -> {r['kind']:8} (short={is_short_word(w)})")

print("\n=== 新长句 -> tier 3 ===")
for t in ("まえにすすんでください",
          "スマートフォンからフィーチャーフォンまでマルチデバイスに対応",
          "コンピュータゲームのメーカーや、業界団体などに関連する人物のカテゴリ。"):
    r = resolve_reference(None, t, tmpl, meta)
    print(f"  {t[:34]:36} -> {r['kind']:8} thr={r['threshold']:.3f} "
          f"morae={len(r.get('contour', []))} downsteps={r.get('cons')}")

print("\n=== 未在库中的 utt + text -> tier 3（不能崩）===")
r = resolve_reference("NOT_IN_DB", "まえにすすんでください", tmpl, meta)
print(f"  kind={r['kind']} thr={r['threshold']}")

print("\n=== 既无 utt 也无 text -> None ===")
print(f"  {resolve_reference(None, None, tmpl, meta)}")
