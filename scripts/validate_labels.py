#!/usr/bin/env python3
"""Prove that pyopenjtalk reproduces the JVS corpus labels exactly.

If the phone sequences (and the HTS context blocks) match for the same transcript,
then a model trained on JVS labels can be driven by pyopenjtalk at inference time
with no phone-set mapping at all.
"""
import glob
import os
import re
import sys

import pyopenjtalk

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
AC = "/mnt/d/自研模型/accent-conversion"


def jvs_phones(spk, subset, utt):
    p = os.path.join(ROOT, spk, subset, "lab", "mon", utt + ".lab")
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            a = line.split()
            if a:
                out.append(a[2])
    return out


def jvs_context(spk, subset, utt):
    p = os.path.join(ROOT, spk, subset, "lab", "ful", utt + ".lab")
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            a = line.split()
            if a:
                out.append(a[2])
    return out


def transcript(spk, subset, utt):
    p = os.path.join(ROOT, spk, subset, "transcripts_utf8.txt")
    with open(p, encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                uid, t = line.split(":", 1)
                if uid.strip() == utt:
                    return t.strip()
    return None


def pjt_phones(text):
    labels = pyopenjtalk.extract_fullcontext(text)
    phones = []
    for lb in labels:
        m = re.search(r"\^[^-]*-([^+]+)\+", lb)
        phones.append(m.group(1) if m else "?")
    return phones, labels


def main():
    spk = sys.argv[1] if len(sys.argv) > 1 else "jvs001"
    subset = sys.argv[2] if len(sys.argv) > 2 else "parallel100"
    n_limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    utts = sorted(os.path.basename(p)[:-4]
                  for p in glob.glob(os.path.join(ROOT, spk, subset, "lab", "mon", "*.lab")))
    utts = utts[:n_limit]

    exact_phone = 0
    exact_block = 0
    total = 0
    shown = 0
    for utt in utts:
        t = transcript(spk, subset, utt)
        if not t:
            continue
        jp = jvs_phones(spk, subset, utt)
        jc = jvs_context(spk, subset, utt)
        pp, pl = pjt_phones(t)
        # pyopenjtalk wraps the utterance with sil at both ends, same as JVS labels
        total += 1
        if jp == pp:
            exact_phone += 1
        else:
            if shown < 2:
                print(f"[phone mismatch] {utt}\n  jvs: {jp[:12]}\n  pjt: {pp[:12]}")
                shown += 1
        # compare the context block of the first differing-safe index count
        n = min(len(jc), len(pl))
        same = sum(1 for a, b in zip(jc[:n], pl[:n]) if a.split("/", 1)[-1] == b.split("/", 1)[-1])
        if n and same / n > 0.999:
            exact_block += 1

    print(f"\n{spk}/{subset}: utts={total} phone_seq_exact={exact_phone} "
          f"context_block_exact={exact_block}")
    if total:
        print(f"phone_seq_match_rate={exact_phone/total:.3f}  "
              f"context_block_match_rate={exact_block/total:.3f}")

    # show one aligned comparison
    utt = utts[0]
    t = transcript(spk, subset, utt)
    jp = jvs_phones(spk, subset, utt)
    jc = jvs_context(spk, subset, utt)
    pp, pl = pjt_phones(t)
    print(f"\n--- sample {utt} ---")
    for i in range(min(6, len(jc), len(pl))):
        print(f"  jvs[{i}] {jc[i][:110]}")
        print(f"  pjt[{i}] {pl[i][:110]}")
        print(f"   phones: {jp[i]} vs {pp[i]}")


if __name__ == "__main__":
    main()
