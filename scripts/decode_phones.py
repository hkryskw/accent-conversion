#!/usr/bin/env python3
"""CTC prefix beam search with phone-LM shallow fusion.

Greedy decoding invents phonemes that Japanese does not allow in that context. Fusing a
phone 3-gram LM while decoding suppresses most of that, so P_user becomes usable for
sequence-level surgery (substitution / insertion / deletion).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import load_model, mel_of  # noqa: E402
from build_phone_lm import logp as lm_logp  # noqa: E402


def beam_decode(log_probs, vocab, inv, lm=None, alpha=0.6, beta=0.4,
                beam=16, topk=5, blank=0):
    T, C = log_probs.shape
    NEG = -1e9
    # beams: prefix tuple -> [logp_blank, logp_nonblank]
    beams = {(): [0.0, NEG]}
    for t in range(T):
        lp = log_probs[t]
        top = np.argsort(lp)[-topk:][::-1]
        new = {}
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            # blank: prefix unchanged
            cur = new.get(prefix, [NEG, NEG])
            cur[0] = np.logaddexp(cur[0], total + lp[blank])
            new[prefix] = cur
            for c in top:
                c = int(c)
                if c == blank:
                    continue
                p = total + lp[c]
                if prefix and prefix[-1] == c:
                    # repeat: emit only through the non-blank path
                    cur = new.get(prefix, [NEG, NEG])
                    cur[1] = np.logaddexp(cur[1], pnb + lp[c])
                    new[prefix] = cur
                    nxt = prefix + (c,)
                    cur = new.get(nxt, [NEG, NEG])
                    cur[1] = np.logaddexp(cur[1], pb + lp[c])
                    new[nxt] = cur
                else:
                    add = 0.0
                    if lm is not None:
                        hist = [inv[k] for k in prefix[-2:]]
                        add = alpha * lm_logp(lm, hist, inv[c]) + beta
                    nxt = prefix + (c,)
                    cur = new.get(nxt, [NEG, NEG])
                    cur[1] = np.logaddexp(cur[1], p + add)
                    new[nxt] = cur
        scored = sorted(new.items(),
                        key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]), reverse=True)
        beams = dict(scored[:beam])
    best = max(beams.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]))
    return [inv[k] for k in best[0]], float(np.logaddexp(*best[1]))


def decode_file(wav, ckpt, lm_path, alpha=0.6, beta=0.4, beam=16, topk=5):
    model, vocab, down = load_model(ckpt)
    inv = {v: k for k, v in vocab.items()}
    lm = pickle.load(open(lm_path, "rb")) if lm_path else None
    x = mel_of(wav).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    return beam_decode(lp, vocab, inv, lm, alpha, beta, beam, topk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt"))
    ap.add_argument("--lm", default=os.path.join(AC, "dataset", "ctc", "phone_lm.pkl"))
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--text", default=None, help="target text, for comparison")
    args = ap.parse_args()

    phones, score = decode_file(args.wav, args.ckpt, args.lm, args.alpha, args.beta,
                                args.beam)
    print(f"LM beam decode ({len(phones)} phones, score {score:.1f}):")
    print(" ".join(phones))
    if args.text:
        sys.path.insert(0, os.path.join(AC, "scripts"))
        from prosody_features import phones_from_text
        tgt = [p["phone"] for p in phones_from_text(args.text)]
        print(f"\ntarget ({len(tgt)}):")
        print(" ".join(tgt))


if __name__ == "__main__":
    main()
