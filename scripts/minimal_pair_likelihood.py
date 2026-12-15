#!/usr/bin/env python3
"""Minimal-pair disambiguation by acoustic likelihood.

Instead of trusting a single decoded sequence, align the audio to BOTH candidate texts
(みて / みって) and compare the CTC scores. The correct hypothesis should win, which is
far more robust than hoping the decoder never hallucinates a 促音.
"""
import os
import sys

import numpy as np
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
from align_phones import load_model, mel_of, ctc_viterbi  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

D = "/mnt/d/自研模型/test-audio"
WORK = os.path.join(AC, "dataset", "testaudio_16k")
CKPTS = {
    "generic(aug)": os.path.join(AC, "dataset", "ctc", "ctc_model_aug.pt"),
    "session": os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt"),
}

PAIRS = [
    ("後ろに見てください.wav", "うしろにみてください", "うしろにみってください"),
    ("後ろにみってください.wav", "うしろにみてください", "うしろにみってください"),
]


def score_text(model, vocab, path, text):
    phones = [p["phone"] for p in phones_from_text(text)]
    if any(p not in vocab for p in phones):
        return None
    idx = [vocab[p] for p in phones]
    m = mel_of(path)
    with torch.no_grad():
        logits = model(m.unsqueeze(0))
    lp = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    _, sc = ctc_viterbi(lp, idx)
    # normalise by the number of phones so longer hypotheses are not favoured
    return sc / len(phones)


for tag, ck in CKPTS.items():
    print(f"\n=== {tag} ({os.path.basename(ck)}) ===")
    model, vocab, down = load_model(ck)
    for fname, no, yes in PAIRS:
        p = os.path.join(WORK, os.path.splitext(fname)[0] + ".wav")
        s_no = score_text(model, vocab, p, no)
        s_yes = score_text(model, vocab, p, yes)
        if s_no is None or s_yes is None:
            print("  (text not covered by vocab)")
            continue
        diff = s_yes - s_no
        pick = "みって (has っ)" if diff > 0 else "みて (no っ)"
        truth = "みって" if "みって" in fname else "みて"
        ok = "OK" if (("っ" in pick) == ("みって" in fname)) else "WRONG"
        print(f"  {fname:30} no-cl {s_no:7.3f}  cl {s_yes:7.3f}  "
              f"delta {diff:+7.3f} -> {pick:16} truth={truth:6} {ok}")
