#!/usr/bin/env python3
"""Word-level Japanese pitch accent from OpenJTalk's NJD `acc` field.

This replaces the hand-written standard-accent tables. Those tables were wrong in ways
that made the tool blame the learner for correct speech, so they had to go.

`acc` semantics, settled empirically against textbook minimal pairs whose accent no
pedagogue disputes (see the regression test):

    acc == 0            heiban       L H H ...    no drop inside the word
    acc == 1            atamadaka    H L L ...    drop after mora 1
    1 < acc < n_mora    nakadaka     L H..H L..L  drop after mora acc
    acc == n_mora       odaka        L H H ...    no drop INSIDE the word;
                                                 the fall lands on the next particle

Why this matters for the detector: for BOTH heiban and odaka the expected fall position
*inside the word* is "none". Comparing an odaka word against a heiban expectation, or
vice versa, is invisible to a within-word drop detector -- the difference only shows on
the following particle. Treating that as a learner error is a false positive, so
`internal_drop()` collapses both cases to 0 and `kind()` keeps them distinguishable.

The older parsed source (HTS full-context field `A`) really does carry no accent
information: あたま and さくら both yield a1 = -2,-1,-1,0,0. Do not go back to it.
"""
import sys

import pyopenjtalk

SKIP_POS = ("記号", "特殊")


def pattern(acc, mora_n):
    """L/H per mora, 1-based. acc == 0 is heiban, acc == mora_n is odaka."""
    if mora_n <= 0:
        return []
    eff = acc if acc > 0 else mora_n      # heiban keeps rising to the end
    lv = []
    for i in range(1, mora_n + 1):
        if i == 1:
            lv.append("H" if eff == 1 else "L")
        else:
            lv.append("H" if i <= eff else "L")
    return lv


def internal_drop(acc, mora_n):
    """Mora after which pitch falls INSIDE the word; 0 means no internal drop.

    heiban and odaka both return 0 -- their difference is outside the word.
    """
    return acc if 0 < acc < mora_n else 0


def kind(acc, mora_n):
    if acc <= 0:
        return "heiban"
    if acc == 1:
        return "atamadaka"
    if acc >= mora_n:
        return "odaka"
    return "nakadaka"


KIND_JA = {"heiban": "平板", "atamadaka": "頭高", "nakadaka": "中高", "odaka": "尾高"}


def words(text):
    """Per-word accent records for `text`.

    Returns a list of dicts: surface, read, mora_n, acc, kind, kind_ja, pattern,
    internal_drop. Words OpenJTalk cannot analyse are marked acc=None rather than
    guessed, so callers can stay silent instead of blaming the learner.
    """
    out = []
    for n in pyopenjtalk.run_frontend(text):
        if n.get("pos") in SKIP_POS:
            continue
        surface = n.get("string") or ""
        read = n.get("read") or n.get("pron") or ""
        mora_n = int(n.get("mora_size") or 0)
        if mora_n <= 0:
            continue
        acc_raw = n.get("acc")
        acc = int(acc_raw) if isinstance(acc_raw, int) or (
            isinstance(acc_raw, str) and acc_raw.isdigit()) else None
        rec = {"surface": surface, "read": read, "mora_n": mora_n, "acc": acc}
        if acc is None:
            rec.update(kind=None, kind_ja="不明", pattern=None, internal_drop=None)
        else:
            acc = min(acc, mora_n + 1)      # guard against odd dictionary values
            rec.update(acc=acc, kind=kind(acc, mora_n), kind_ja=KIND_JA[kind(acc, mora_n)],
                       pattern=pattern(acc, mora_n),
                       internal_drop=internal_drop(acc, mora_n))
        out.append(rec)
    return out


def nucleus(text):
    """Backward-compatible single-word helper: (mora_count, nucleus_position).

    nucleus position is 1-based, 0 means heiban (no nucleus inside the word).
    """
    ws = words(text)
    if not ws:
        return 0, 0
    w = ws[0]
    return w["mora_n"], (w["acc"] or 0)


def describe(text):
    """One-line human summary, e.g. 'こころ 3拍 中高(2) L-H-L'."""
    parts = []
    for w in words(text):
        if w["acc"] is None:
            parts.append(f"{w['surface']} ?拍=?(不明)")
            continue
        pat = "-".join(w["pattern"])
        parts.append(f"{w['surface']} {w['mora_n']}拍 {w['kind_ja']}({w['acc']}) {pat}")
    return " / ".join(parts)


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["こころ", "橋", "箸", "端", "あたま", "さくら",
                               "いもうと", "たまご", "まえにすすんでください"]):
        print(f"{t:12} {describe(t)}")
