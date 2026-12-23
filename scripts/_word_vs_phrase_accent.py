#!/usr/bin/env python3
"""How wrong is the WORD-level accent feature if you compare it with the PHRASE-level accent?

For the 100 JVS parallel sentences:
  * word-level H/L  = the feature the BiGRU actually receives (accent_nucleus.pattern per word)
  * phrase-level H/L = OpenJTalk's accent-phrase realisation, read off the HTS label A-field
    (A:x+p+z -> nucleus position k = p - x, phrase length n = p + z - 1)
Compare mora by mora. Also break down by POS and by phrase-initial position.
"""
import collections
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import pyopenjtalk  # noqa: E402
import jvs_prosody as jp  # noqa: E402
from probe_mora_seq import text_morae  # noqa: E402


def pattern_from_k(k, n):
    if n <= 0 or k <= 0:
        return None
    if k == 1:
        return ["H"] + ["L"] * (n - 1)
    return ["L"] + ["H"] * (k - 1) + ["L"] * (n - k)


def a_fields(label):
    f = label.split("/")
    if len(f) < 2 or not f[1].startswith("A:"):
        return None
    parts = f[1][2:].split("+")
    if len(parts) != 3 or "xx" in parts:
        return None
    try:
        return tuple(int(x) for x in parts)
    except ValueError:
        return None


texts = jp.transcripts("parallel100")
print(f"texts: {len(texts)}")

total = 0
match = 0
per_pos = collections.defaultdict(lambda: [0, 0])     # pos -> [match, total]
per_sent = []
examples = []
skipped = 0

for utt in sorted(texts):
    text = texts[utt]
    morae, per_phone = text_morae(text)
    if morae is None:
        skipped += 1
        continue
    labels = pyopenjtalk.extract_fullcontext(text)
    if len(labels) != len(per_phone):
        skipped += 1
        continue
    # one A-triple per mora
    a_of = [None] * len(morae)
    for lb, mi in zip(labels, per_phone):
        if mi < 0 or a_of[mi] is not None:
            continue
        a_of[mi] = a_fields(lb)
    # phrase-level H/L
    phrase_hl = [None] * len(morae)
    for mi, a in enumerate(a_of):
        if a is None:
            continue
        x, p, z = a
        k = p - x
        n = p + z - 1
        pat = pattern_from_k(k, n)
        if pat and 1 <= p <= len(pat):
            phrase_hl[mi] = pat[p - 1]
    s_match = s_total = 0
    for mi, m in enumerate(morae):
        wl = "H" if m.get("level") == 1 else "L"
        pl = phrase_hl[mi]
        if pl is None:
            continue
        total += 1
        s_total += 1
        pos = m.get("pos", "?")
        per_pos[pos][1] += 1
        ok = (wl == pl)
        if ok:
            match += 1
            s_match += 1
            per_pos[pos][0] += 1
        else:
            if len(examples) < 12:
                examples.append((utt, mi, m.get("vowel"), pos, wl, pl))
    if s_total:
        per_sent.append((utt, s_match, s_total))

print(f"\nmorae compared: {total}   word-level == phrase-level: {match} "
      f"({match/max(total,1)*100:.1f}%)   sentences skipped: {skipped}")

print("\nby POS (word-level vs phrase-level):")
for pos, (ok, n) in sorted(per_pos.items(), key=lambda kv: -kv[1][1])[:10]:
    print(f"  {pos:6}  match {ok}/{n} ({ok/n*100:.1f}%)")

print("\nfirst mismatches (utt, mora, vowel, pos, word-level, phrase-level):")
for e in examples:
    print("  ", e)

# per-sentence mismatch counts
bad = [(u, t - m) for (u, m, t) in per_sent if m < t]
print(f"\nsentences with >=1 mismatch: {len(bad)}/{len(per_sent)}")
print("  top:", sorted(bad, key=lambda x: -x[1])[:10])
