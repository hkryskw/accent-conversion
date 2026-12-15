#!/usr/bin/env python3
"""Per-session speaker adaptation for the phone aligner.

A new recording session (different mic, gain, room) shifts the features enough to break
phone decoding. Three to five sentences from that session are enough to recover it:

    python adapt_session.py --dir test_inbox --transcripts session.json \
        --ckpt dataset/ctc/ctc_model_aug.pt --out dataset/ctc/ctc_session.pt

`session.json` maps audio file name -> correct text.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_ctc import CTCNet, collate  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import load_normalised  # noqa: E402

SR, N_FFT, HOP, N_MEL = 16000, 400, 160, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MEL, f_min=0, f_max=8000)


def feats(path, cmvn):
    y, sr = load_normalised(path, SR)          # level-normalised first
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    if cmvn:
        m = m - m.mean()
    return m.transpose(0, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt"))
    ap.add_argument("--out", default=os.path.join(AC, "dataset", "ctc", "ctc_session.pt"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    vocab_list = ck["vocab"]
    vocab = {p: i + 1 for i, p in enumerate(vocab_list)}
    cmvn = bool(ck.get("cmvn", False))

    texts = json.load(open(args.transcripts, encoding="utf-8"))
    items = []
    for name, text in sorted(texts.items()):
        path = os.path.join(args.dir, name)
        if not os.path.exists(path):
            print(f"  [skip] missing {path}")
            continue
        m = feats(path, cmvn)
        ph = [vocab[p["phone"]] for p in phones_from_text(text)]
        items.append((m, ph))
        print(f"  {name}: {m.shape[0]} frames, {len(ph)} phones")
    if not items:
        raise SystemExit("no usable utterances")
    print(f"{len(items)} session utterances, cmvn={cmvn}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CTCNet(len(vocab_list) + 1, ck["hid"], ck.get("down", 2)).to(dev)
    model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        order = np.random.permutation(len(items))
        for bi in range(0, len(order), args.batch):
            idx = order[bi:bi + args.batch]
            if len(idx) < 2:
                continue
            x = nn.utils.rnn.pad_sequence([torch.from_numpy(items[i][0]) for i in idx],
                                          batch_first=True).to(dev)
            y = nn.utils.rnn.pad_sequence(
                [torch.tensor(items[i][1], dtype=torch.long) for i in idx],
                batch_first=True).to(dev)
            xl = torch.tensor([items[i][0].shape[0] for i in idx])
            yl = torch.tensor([len(items[i][1]) for i in idx])
            logits = model(x)
            lp = F.log_softmax(logits, dim=-1).transpose(0, 1)
            in_len = torch.div(xl, model.down, rounding_mode="floor").to(torch.long)
            loss = ctc(lp, y, in_len, yl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        print(f"epoch {ep}: loss {tot/max(nb,1):.3f}", flush=True)
    torch.save({"model": model.state_dict(), "vocab": vocab_list, "hid": ck["hid"],
                "down": ck.get("down", 2), "cmvn": cmvn}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
