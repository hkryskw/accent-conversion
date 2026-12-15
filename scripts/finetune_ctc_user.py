#!/usr/bin/env python3
"""Adapt the phone CTC to the learner by fine-tuning on their 10 recordings.

Free-decoding error rate on the learner is ~27% versus ~0% on JVS, which is far too high
to trust P_user. Ten utterances is little, so we mix in JVS utterances to avoid
catastrophic forgetting, and keep the LR low.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_ctc import CTCNet, collate  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
CT = os.path.join(AC, "dataset", "ctc")
MELC = os.path.join(CT, "mel")
SR, N_FFT, HOP, N_MEL = 16000, 400, 160, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MEL, f_min=0, f_max=8000)


def user_mel(path, cache):
    if os.path.exists(cache):
        return np.load(cache).astype("float32")
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    t = torch.from_numpy(y).unsqueeze(0)
    if sr != SR:
        t = torchaudio.functional.resample(t, sr, SR)
    m = torch.log(mel_tf(t).squeeze(0).clamp_min(1e-5)).transpose(0, 1).numpy()
    np.save(cache, m.astype("float16"))
    return m.astype("float32")


class Mixed(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jvs-mix", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ckpt", default=os.path.join(CT, "ctc_model_d2.pt"))
    ap.add_argument("--out", default=os.path.join(CT, "ctc_model_d2_user.pt"))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    vocab_list = ck["vocab"]
    vocab = {p: i + 1 for i, p in enumerate(vocab_list)}

    items = []
    # user data
    texts = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))
    for name, text in sorted(texts.items()):
        m = user_mel(os.path.join(D16, name), f"/tmp/umel_{name}.npy")
        ph = [vocab[p["phone"]] for p in phones_from_text(text)]
        items.append((m, ph))
        print(f"  user {name}: {m.shape[0]} frames, {len(ph)} phones")
    n_user = len(items)

    # JVS replay
    rows = [json.loads(l) for l in open(os.path.join(CT, "manifest.jsonl"),
                                        encoding="utf-8")]
    random.seed(0)
    random.shuffle(rows)
    for r in rows[: args.jvs_mix]:
        f = os.path.join(MELC, r["utt_id"].replace("/", "_") + ".npy")
        if not os.path.exists(f):
            continue
        items.append((np.load(f).astype("float32").T,   # cache is (80, T) -> (T, 80)
                      [vocab[p] for p in r["phones"]]))
    print(f"dataset: {n_user} user + {len(items)-n_user} jvs replay")

    dl = torch.utils.data.DataLoader(Mixed(items), batch_size=args.batch, shuffle=True,
                                     collate_fn=collate, num_workers=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CTCNet(len(vocab_list) + 1, ck["hid"], ck.get("down", 2)).to(dev)
    model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        # weight user samples higher by oversampling them
        order = list(range(len(items)))
        random.shuffle(order)
        order = [i for i in order if i < n_user] * 8 + [i for i in order if i >= n_user]
        random.shuffle(order)
        for bi in range(0, len(order), args.batch):
            idx = order[bi:bi + args.batch]
            if len(idx) < 2:
                continue
            x = nn.utils.rnn.pad_sequence([torch.from_numpy(items[i][0]) for i in idx],
                                          batch_first=True)
            y = nn.utils.rnn.pad_sequence(
                [torch.tensor(items[i][1], dtype=torch.long) for i in idx], batch_first=True)
            x, y = x.to(dev), y.to(dev)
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
                    "down": ck.get("down", 2)}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
