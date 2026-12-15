#!/usr/bin/env python3
"""P1-c: phone-level CTC acoustic model on JVS (the forced aligner's backbone).

40 phone classes + blank, log-mel input, conv downsampling x4 + BiGRU, CTC loss.
After training, `align_with_ctc` uses torchaudio's forced_align to get per-phone
boundaries for arbitrary audio + transcript.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

AC = "/mnt/d/自研模型/accent-conversion"
CT = os.path.join(AC, "dataset", "ctc")
MEL = os.path.join(CT, "mel")


class PhoneDS(Dataset):
    def __init__(self, rows, vocab, cmvn=False, aug=False):
        self.rows = rows
        self.v = vocab
        self.cmvn = cmvn
        self.aug = aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        utt = r["utt_id"].replace("/", "_")
        m = np.load(os.path.join(MEL, utt + ".npy")).astype("float32")   # (80, T)
        if self.cmvn:
            # remove recording level: a 20 dB quieter take yields the same features
            m = m - m.mean()
        if self.aug:
            # random gain (a constant in the log domain), a synthetic noise floor and
            # SpecAugment -- all cheap ways to survive unknown channels
            m = m + np.random.uniform(-6.0, 6.0)
            if np.random.rand() < 0.5:
                floor = m.mean() - np.random.uniform(15.0, 35.0)
                m = np.maximum(m, floor)
            if np.random.rand() < 0.5:                     # time masking
                T = m.shape[1]
                w = np.random.randint(1, max(2, T // 12))
                s = np.random.randint(0, max(1, T - w))
                m[:, s:s + w] = m.min()
            if np.random.rand() < 0.3:                     # freq masking
                w = np.random.randint(1, 9)
                s = np.random.randint(0, max(1, 80 - w))
                m[s:s + w, :] = m.min()
        x = torch.from_numpy(m).transpose(0, 1)          # (T, 80)
        y = torch.tensor([self.v[p] for p in r["phones"]], dtype=torch.long)
        return x, y


def collate(batch):
    xs, ys = zip(*batch)
    xl = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    yl = torch.tensor([y.shape[0] for y in ys], dtype=torch.long)
    x = nn.utils.rnn.pad_sequence(xs, batch_first=True)   # (B, T, 80)
    y = nn.utils.rnn.pad_sequence(ys, batch_first=True)
    return x, xl, y, yl


class CTCNet(nn.Module):
    def __init__(self, n_out, hid=256, down=2):
        super().__init__()
        self.down = down
        layers = [nn.Conv1d(80, hid, 5, padding=2), nn.BatchNorm1d(hid), nn.GELU()]
        if down >= 2:
            layers += [nn.Conv1d(hid, hid, 5, stride=2, padding=2),
                       nn.BatchNorm1d(hid), nn.GELU()]
        layers += [nn.Conv1d(hid, hid, 3, padding=1), nn.BatchNorm1d(hid), nn.GELU()]
        if down == 4:
            layers += [nn.Conv1d(hid, hid, 3, stride=2, padding=1),
                       nn.BatchNorm1d(hid), nn.GELU()]
        self.conv = nn.Sequential(*layers)
        self.rnn = nn.GRU(hid, hid, num_layers=3, batch_first=True,
                          bidirectional=True, dropout=0.1)
        self.out = nn.Linear(hid * 2, n_out)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(h)
        return self.out(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--down", type=int, default=2,
                    help="temporal downsampling: 2 -> 20 ms frames, 4 -> 40 ms")
    ap.add_argument("--cmvn", action="store_true",
                    help="subtract the per-utterance mel mean (level invariance)")
    ap.add_argument("--aug", action="store_true",
                    help="random gain / noise floor / SpecAugment")
    ap.add_argument("--out", default=os.path.join(AC, "dataset", "ctc", "ctc_model.pt"))
    args = ap.parse_args()

    vocab_list = json.load(open(os.path.join(CT, "vocab.json"), encoding="utf-8"))["phones"]
    vocab = {p: i + 1 for i, p in enumerate(vocab_list)}     # 0 = blank
    rows = [json.loads(l) for l in open(os.path.join(CT, "manifest.jsonl"), encoding="utf-8")]
    random.seed(0)
    random.shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    tr, va = rows[n_val:], rows[:n_val]
    print(f"train={len(tr)} val={len(va)} classes={len(vocab_list)+1}")

    ds_tr = PhoneDS(tr, vocab, cmvn=args.cmvn, aug=args.aug)
    ds_va = PhoneDS(va, vocab, cmvn=args.cmvn, aug=False)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                        collate_fn=collate, num_workers=4)
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=args.batch, shuffle=False,
                                        collate_fn=collate, num_workers=2)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CTCNet(len(vocab_list) + 1, args.hid, args.down).to(dev)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model params {n_par:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    best = 1e9
    for ep in range(args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, xl, y, yl in dl_tr:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            lp = F.log_softmax(logits, dim=-1).transpose(0, 1)   # (T, B, C)
            in_len = torch.div(xl, model.down, rounding_mode="floor").to(torch.long)
            loss = ctc(lp, y, in_len, yl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
            if nb % 100 == 0:
                print(f"  ep{ep} {nb}/{len(dl_tr)} loss={tot/nb:.3f} "
                      f"{(time.time()-t0)/nb:.2f}s/b", flush=True)
        sched.step()

        model.eval()
        vtot, vnb = 0.0, 0
        with torch.no_grad():
            for x, xl, y, yl in dl_va:
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                lp = F.log_softmax(logits, dim=-1).transpose(0, 1)
                in_len = torch.div(xl, model.down, rounding_mode="floor").to(torch.long)
                vtot += float(ctc(lp, y, in_len, yl))
                vnb += 1
        vl = vtot / max(vnb, 1)
        print(f"epoch {ep}: train {tot/max(nb,1):.3f}  val {vl:.3f}  "
              f"{time.time()-t0:.0f}s", flush=True)
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "vocab": vocab_list,
                        "hid": args.hid, "down": args.down, "cmvn": args.cmvn,
                        "val_loss": vl},
                       args.out)
            print(f"  saved {args.out} (val {vl:.3f})", flush=True)

    print("done. best val", best)


if __name__ == "__main__":
    main()
