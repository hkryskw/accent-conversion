#!/usr/bin/env python3
"""Phone-level n-gram LM built from the JVS labels.

Greedy CTC decoding of accented speech invents substitutions (m->w, s->z), which makes
any sequence comparison useless. A phone LM restrains the decode to sequences that are
legal Japanese, which is the cheapest way to make P_user trustworthy.
"""
import argparse
import collections
import glob
import json
import math
import os
import pickle

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
AC = "/mnt/d/自研模型/accent-conversion"
OUT = os.path.join(AC, "dataset", "ctc", "phone_lm.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=3)
    args = ap.parse_args()

    seqs = []
    for spk in sorted(glob.glob(os.path.join(ROOT, "jvs*"))):
        for subset in ("parallel100", "nonpara30"):
            for lab in glob.glob(os.path.join(spk, subset, "lab", "mon", "*.lab")):
                ph = []
                for line in open(lab, encoding="utf-8"):
                    a = line.split()
                    if len(a) >= 3:
                        ph.append(a[2])
                if ph:
                    seqs.append(ph)
    print(f"utterances={len(seqs)}")

    n = args.order
    counts = {k: collections.Counter() for k in range(1, n + 1)}
    ctx = {k: collections.Counter() for k in range(1, n + 1)}
    vocab = set()
    for ph in seqs:
        vocab.update(ph)
        padded = ["<s>"] * (n - 1) + ph + ["</s>"]
        for i in range(n - 1, len(padded)):
            for k in range(1, n + 1):
                hist = tuple(padded[i - k:i])
                counts[k][(hist, padded[i])] += 1
                ctx[k][hist] += 1

    # interpolated (stupid-backoff-ish) log probabilities
    model = {"n": n, "vocab": sorted(vocab), "counts": {}, "ctx": {},
             "lambda": {}}
    for k in range(1, n + 1):
        model["counts"][k] = dict(counts[k])
        model["ctx"][k] = dict(ctx[k])
        model["lambda"][k] = 1.0 / k
    total = sum(model["lambda"].values())
    for k in model["lambda"]:
        model["lambda"][k] /= total

    # precompute unigram probs for OOV smoothing
    uni = collections.Counter()
    for ph in seqs:
        uni.update(ph)
    tot = sum(uni.values())
    V = len(vocab)
    model["unigram_logp"] = {p: math.log((c + 0.5) / (tot + 0.5 * V)) for p, c in uni.items()}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pickle.dump(model, open(OUT, "wb"))
    print(f"order={n} vocab={len(vocab)} -> {OUT}")
    for w in ("a", "m", "k", "cl", "N", "pau", "sil"):
        print(f"  logp({w}|a) = {logp(model, ['a'], w):.2f}")


def logp(model, hist, token):
    """Interpolated log P(token | hist)."""
    n = model["n"]
    total = 0.0
    for k in range(1, n + 1):
        h = tuple(hist[-(k - 1):]) if k > 1 else ()
        c = model["counts"][k].get((h, token), 0)
        d = model["ctx"][k].get(h, 0)
        p = (c / d) if d else 0.0
        total += model["lambda"][k] * p
    if total <= 0:
        return model["unigram_logp"].get(token, -12.0)
    return math.log(total)


if __name__ == "__main__":
    main()
