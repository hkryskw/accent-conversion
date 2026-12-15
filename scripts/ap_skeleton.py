#!/usr/bin/env python3
"""Route A: rule-generated accent skeleton from explicit accent phrases (APs).

Rationale: standard accent is SYMBOLIC (which mora the fall follows), not a statistical
average of F0 contours. Build the contour from rules and calibrate only the physical
parameters (downstep depth, declination slope, catathesis) against JVS.

AP segmentation
---------------
`run_frontend` gives per-word `chain_flag`: 1 = merges with the PREVIOUS word into one
accent phrase, 0 = starts a new phrase, -1 = sentence-initial. Verified on phrases with
unambiguous structure:
    また、東寺のように  -> -1, 0, 1, 0, 1  =>  [また][東寺の][ように]
    ねこがすきです      -> -1, 1, 0, 1     =>  [ねこが][すきです]

Two traps handled here:
* `pron` can carry a devoicing apostrophe (ネコ' etc). Keeping it would inject a phantom
  mora and break alignment with the templates, so only kana is kept.
* `acc` may exceed the word's mora count (コンピュータ reports acc=6 for 5 morae -- the
  OpenJTalk odaka convention). It is clamped to the word length, otherwise the nucleus
  lands on the NEXT word's first mora.

Contour rules per AP
--------------------
* the FIRST accented word in the AP supplies the phrase's single nucleus; later accents in
  the same phrase are suppressed (the Japanese accent-phrase rule);
* mora 1 = L (H if the nucleus is mora 1); morae 2..nuc = H; after the nucleus pitch drops
  by `down_step` and stays L to the end of the AP;
* a flat (heiban) AP is L then H to the end;
* each preceding ACCENTED AP lowers the next AP's baseline by `catathesis`;
* a global linear declination of `decl_per_mora` per mora is added.
"""
import os
import sys

import numpy as np
import pyopenjtalk

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from phase2_mora import split_morae  # same small-kana convention as the rest

SKIP_POS = ("記号", "特殊")


def _kana_only(s):
    """Keep kana and the long-vowel mark; drop apostrophes and anything else."""
    out = []
    for ch in s:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or ch in "ー":
            out.append(ch)
    return "".join(out)


def ap_words(text):
    """[[(pron, morae, acc)] ...] grouped into accent phrases."""
    aps, cur = [], []
    for n in pyopenjtalk.run_frontend(text):
        if n.get("pos") in SKIP_POS:
            continue
        pron = _kana_only(n.get("pron") or n.get("read") or "")
        morae = split_morae(pron)
        if not morae:
            continue
        acc = int(n.get("acc") or 0)
        cf = n.get("chain_flag")
        if cf != 1 and cur:
            aps.append(cur)
            cur = []
        cur.append((pron, morae, acc))
    if cur:
        aps.append(cur)
    return aps


def ap_skeleton(text, down_step=3.5, decl_per_mora=0.08, catathesis=1.0,
                return_detail=False):
    """Per-mora pitch contour in semitones (origin arbitrary; correlation is shift-free)."""
    aps = ap_words(text)
    levels, details = [], []
    ap_baseline = 0.0
    for a in aps:
        n_mora = sum(len(m) for _, m, _ in a)
        nuc, off = 0, 0
        for _, morae, acc in a:
            if acc > 0:
                nuc = min(off + min(acc, len(morae)), n_mora)
                break
            off += len(morae)
        seg = []
        for i in range(1, n_mora + 1):
            if nuc == 0:                       # heiban: L then H to the end
                seg.append(-down_step if i == 1 else 0.0)
            elif i == 1:
                seg.append(0.0 if nuc == 1 else -down_step)
            elif i <= nuc:
                seg.append(0.0)
            else:
                seg.append(-down_step)
        details.append({"n_mora": n_mora, "nuc": nuc, "ap_baseline": ap_baseline,
                        "first_word": a[0][0] if a else ""})
        levels.extend([s + ap_baseline for s in seg])
        if nuc > 0:
            ap_baseline -= catathesis
    out = np.array(levels, dtype=float)
    if len(out):
        out = out + np.arange(len(out)) * (-decl_per_mora)
    return (out, details) if return_detail else out


def mora_kana(text):
    return [m for a in ap_words(text) for _, morae, _ in a for m in morae]


if __name__ == "__main__":
    for t in ("はしを", "こころが", "ねこがすきです",
              "コンピュータゲームのメーカーや"):
        v, det = ap_skeleton(t, return_detail=True)
        print("=" * 62)
        print(t)
        print("  morae   :", mora_kana(t))
        print("  skeleton:", " ".join(f"{x:+.2f}" for x in v))
        for d in det:
            print(f"    AP n_mora={d['n_mora']:2d} nuc={d['nuc']:2d} "
                  f"baseline={d['ap_baseline']:+.2f}  ({d['first_word']})")
