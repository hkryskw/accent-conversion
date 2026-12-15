#!/usr/bin/env python3
"""Phase 2, part 1: mora-level pronunciation error detection.

Target morae come from pyopenjtalk on the intended text; actual morae and their
timings come from faster-whisper word timestamps (the kana reading of each word is
split into morae). The two sequences are aligned with difflib, and every
replacement/deletion/insertion is classified:

  促音脱落   っ present in target, absent in the actual morae
  長音短縮   ー / long-vowel mora missing (おう -> お)
  子音混淆   same vowel, different onset consonant (つ -> す)
  撥音        ん missing or replaced
  余剰モーラ  extra mora the text does not have
  その他      anything else
"""
import difflib
import json
import os
import sys

import pyopenjtalk

PUNCT = set("、。！？ 　「」『』・,.!?")
SMALL = set("ャュョァィゥェォヮャュョ")
VOWELS = set("アイウエオ")


def split_morae(kana):
    out = []
    for ch in kana:
        if ch in PUNCT:
            continue
        if ch in SMALL and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def kana_of(s):
    try:
        return pyopenjtalk.g2p(s, kana=True)
    except Exception:
        return ""


def target_morae(text):
    return split_morae(kana_of(text))


def actual_morae(word_timings):
    """[(mora, t0, t1)] for the whole transcription, timed across the ASR words.

    g2p MUST be run once on the WHOLE transcription, never on a word fragment. An
    isolated kanji fragment gets its standalone dictionary reading, which is often
    longer than it was in context:

        進  (inside すすんで)  g2p("進")  = ススム  -> 3 morae, context has 2
        応  (inside おう)      g2p("応")  = コタエ  -> 3 morae, context has 2

    Every such fragment injected a phantom mora, which surfaced as 余剰モーラ and made
    the pipeline surgically replace correctly-pronounced words (進 -> ススン). It hit
    any bare-kanji verb/compound Whisper emitted, so it was systematic, not an edge case.

    Times stay per-word: the whole-string mora list is split across words in proportion
    to the raw text length, then spread evenly inside each word.
    """
    if not word_timings:
        return []
    text = "".join(w["word"] for w in word_timings)
    flat = split_morae(kana_of(text))
    if not flat:
        return []
    weights = [max(len(w["word"]), 1) for w in word_timings]
    total_w = float(sum(weights))

    out, idx, cum = [], 0, 0.0
    for w, wt in zip(word_timings, weights):
        cum += wt
        end_i = int(round(len(flat) * cum / total_w))
        end_i = max(end_i, idx)
        seg = flat[idx:end_i]
        if seg:
            step = max(w["end"] - w["start"], 0.01) / len(seg)
            for j, m in enumerate(seg):
                out.append([m, w["start"] + j * step, w["start"] + (j + 1) * step])
        idx = end_i
    # rounding can leave a mora or two unassigned; pin them to the last word
    if idx < len(flat):
        w = word_timings[-1]
        step = max(w["end"] - w["start"], 0.01) / max(len(flat) - idx, 1)
        for j, m in enumerate(flat[idx:]):
            out.append([m, w["end"] - (len(flat) - idx - j) * step,
                        w["end"] - (len(flat) - idx - j - 1) * step])
    return [(m, t0, t1) for m, t0, t1 in out]


def _classify(exp, got, prev_exp):
    if exp == "":
        return "余剰モーラ"
    # A mora the text has but the speaker never produced. This used to fall through to
    # その他, which buried real omissions (e.g. a dropped ナ/ド) in a catch-all label.
    if got == "":
        if exp == "ッ":
            return "促音脱落"
        if exp == "ン":
            return "撥音脱落"
        return "漏读/脱落"
    if exp == "ッ":
        return "促音脱落"
    if exp == "ー" or (prev_exp and prev_exp in VOWELS and exp in VOWELS):
        return "長音短縮"
    if exp == "ン":
        return "撥音"
    if got and exp and exp[-1] == got[-1] and exp[:-1] != got[:-1]:
        return "子音混淆"
    return "その他"


def detect(text, words):
    """Returns (ops, errors). ops mirrors difflib opcodes over mora indices."""
    tgt = target_morae(text)
    act = actual_morae(words)
    acts = [a[0] for a in act]
    sm = difflib.SequenceMatcher(a=tgt, b=acts, autojunk=False)

    ops, errors = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        rec = {"tag": tag, "tgt": tgt[i1:i2], "act": acts[j1:j2],
               "tgt_idx": [i1, i2], "act_idx": [j1, j2]}
        if tag == "equal":
            ops.append(rec)
            continue
        t0 = act[j1][1] if j1 < len(act) else None
        t1 = act[j2 - 1][2] if j2 > j1 else t0
        rec["time"] = [round(t0, 3) if t0 is not None else None,
                       round(t1, 3) if t1 is not None else None]
        ops.append(rec)
        n = max(i2 - i1, j2 - j1)
        for k in range(n):
            exp = tgt[i1 + k] if i1 + k < i2 else ""
            got = acts[j1 + k] if j1 + k < j2 else ""
            prev = tgt[i1 + k - 1] if i1 + k - 1 >= 0 else ""
            errors.append({"type": _classify(exp, got, prev),
                           "expected": exp, "heard": got,
                           "mora_index": i1 + k,
                           "time": rec["time"]})
    return ops, errors, tgt, act


def main():
    AC = "/mnt/d/自研模型/accent-conversion"
    texts = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                           encoding="utf-8"))
    timings = json.load(open(os.path.join(AC, "my_shadowing_16k", "word_timings.json"),
                             encoding="utf-8"))
    out = {}
    total_err = 0
    for name in sorted(texts):
        _, errors, tgt, act = detect(texts[name], timings[name]["words"])
        total_err += len(errors)
        out[name] = {"text": texts[name], "n_target_morae": len(tgt),
                     "n_actual_morae": len(act), "errors": errors}
        print(f"\n=== {name}  ({len(tgt)} target morae, {len(act)} heard) ===")
        if not errors:
            print("  无错误")
        for e in errors:
            print(f"  [{e['type']:8}] 期望「{e['expected'] or '-'}」 实际「{e['heard'] or '-'}」"
                  f"  @ {e['time'][0]}-{e['time'][1]}s")
    print(f"\nTOTAL errors={total_err} over {len(texts)} utterances")
    p = os.path.join(AC, "my_shadowing_16k", "mora_errors.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("written ->", p)


if __name__ == "__main__":
    main()
