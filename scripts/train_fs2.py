#!/usr/bin/env python3
"""P3: multi-speaker FastSpeech2 with an external-prosody BYPASS.

Training: the internal duration and pitch predictors take part in the loss (so the
encoder learns real context representations), exactly as Gemini suggested.

Inference: `infer(..., durations_ms=..., f0_hz=...)` skips both predictors and feeds
the edited prosody straight into the length regulator and decoder. That is the interface
Route F needs: (P_edited, D_edited, F0_edited) -> mel -> vocoder.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

AC = "/mnt/d/自研模型/accent-conversion"
CT = os.path.join(AC, "dataset", "ctc")
MEL = os.path.join(AC, "dataset", "mel22")
PAIRS = os.path.join(AC, "dataset", "pairs.parquet")
FRAME_MS = 256 / 22050 * 1000.0          # 11.61 ms per mel frame
JVS_MEL_MEAN = -2.34                      # 22 kHz log-mel mean; added back before the vocoder


# ------------------------------------------------------------------ data
class UtteranceSet(torch.utils.data.Dataset):
    def __init__(self, df, split, vocab, spk2id):
        self.vocab = vocab
        self.spk2id = spk2id
        d = df[df["split"] == split]
        self.utts = []
        for utt, g in d.groupby("utt_id", sort=False):
            g = g.sort_values("idx")
            self.utts.append({
                "utt": utt,
                "spk": int(spk2id[g["spk_id"].iloc[0]]),
                "phones": [vocab[p] for p in g["phone"]],
                "dur_ms": g["dur_ms"].to_numpy("float32"),
                "f0": g["f0_hz"].to_numpy("float32"),
            })

    def __len__(self):
        return len(self.utts)

    def __getitem__(self, i):
        u = self.utts[i]
        mel = np.load(os.path.join(MEL, u["utt"].replace("/", "_") + ".npy"))
        mel = mel.astype("float32")
        # level normalisation: a 20 dB quieter recording must yield the same features.
        # The constant is added back before the vocoder (see JVS_MEL_MEAN).
        mel = mel - float(mel.mean())
        return (torch.tensor(u["phones"], dtype=torch.long),
                torch.tensor(u["dur_ms"], dtype=torch.float32),
                torch.tensor(u["f0"], dtype=torch.float32),
                torch.tensor(u["spk"], dtype=torch.long),
                torch.from_numpy(mel).transpose(0, 1))


def collate(batch):
    ph, du, f0, spk, mel = zip(*batch)
    return (nn.utils.rnn.pad_sequence(ph, batch_first=True),
            nn.utils.rnn.pad_sequence(du, batch_first=True),
            nn.utils.rnn.pad_sequence(f0, batch_first=True),
            torch.stack(spk),
            nn.utils.rnn.pad_sequence(mel, batch_first=True),
            torch.tensor([m.shape[0] for m in mel]))


# ------------------------------------------------------------------ model
def conv_block(cin, cout, k=5, drop=0.1):
    # GroupNorm(1, C) normalises over channels+time for a (B, C, T) tensor, which is
    # what LayerNorm would need a transpose for.
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding=k // 2), nn.GELU(), nn.Dropout(drop),
        nn.Conv1d(cout, cout, k, padding=k // 2), nn.GELU(),
        nn.GroupNorm(1, cout),
    )


class FastSpeech2(nn.Module):
    def __init__(self, n_phone, n_spk, mel_dim=80, hid=256, n_blk=4):
        super().__init__()
        self.emb = nn.Embedding(n_phone, hid, padding_idx=0)
        self.spk = nn.Embedding(n_spk, hid)
        self.enc = nn.ModuleList([conv_block(hid, hid) for _ in range(n_blk)])
        self.dur_head = nn.Sequential(nn.Conv1d(hid, hid, 3, padding=1), nn.GELU(),
                                      nn.Conv1d(hid, 1, 1))
        self.f0_head = nn.Sequential(nn.Conv1d(hid, hid, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(hid, 1, 1))
        self.dec = nn.ModuleList([conv_block(hid, hid) for _ in range(n_blk)])
        self.out = nn.Linear(hid, mel_dim)

    def encode(self, phones, spk):
        x = self.emb(phones) + self.spk(spk).unsqueeze(1)
        h = x.transpose(1, 2)
        for b in self.enc:
            h = b(h) + h
        return h.transpose(1, 2)                       # (B, T, H)

    def length_regulate(self, h, frames, target_len=None):
        out = []
        for b in range(h.shape[0]):
            rep = frames[b].clamp(min=0).long()
            parts = [h[b, i:i + 1].expand(int(rep[i]), -1)
                     for i in range(rep.shape[0]) if rep[i] > 0]
            out.append(torch.cat(parts, 0) if parts else h[b, :0])
        n = target_len or max(o.shape[0] for o in out)
        z = h.new_zeros((h.shape[0], n, h.shape[2]))
        for b, o in enumerate(out):
            m = min(n, o.shape[0])
            z[b, :m] = o[:m]
        return z

    def decode(self, z):
        x = z.transpose(1, 2)
        for b in self.dec:
            x = b(x) + x
        return self.out(x.transpose(1, 2))             # (B, Tmel, 80)

    def forward(self, phones, spk, dur_ms=None, f0_hz=None, mel_len=None):
        h = self.encode(phones, spk)
        if dur_ms is None:                             # training path: predictors fire
            dur_pred = F.softplus(self.dur_head(h.transpose(1, 2)).squeeze(1))
            f0_pred = self.f0_head(h.transpose(1, 2)).squeeze(1)
            dur_ms = dur_pred * 100.0
            f0_hz = f0_pred
        frames = (dur_ms / FRAME_MS).round().clamp(min=1)
        z = self.length_regulate(h, frames, mel_len)
        return self.decode(z), dur_ms, f0_hz


# ------------------------------------------------------------------ inference API
@torch.no_grad()
def infer(model, phones, spk_id, durations_ms, f0_hz, vocoder=None):
    """BYPASS: the edited (phones, durations, F0) go straight to the decoder."""
    model.eval()
    dev = next(model.parameters()).device
    ph = torch.tensor([phones], dtype=torch.long, device=dev)
    spk = torch.tensor([spk_id], dtype=torch.long, device=dev)
    dur = torch.tensor([durations_ms], dtype=torch.float32, device=dev)
    mel = model(ph, spk, dur_ms=dur)[0]
    mel = mel + JVS_MEL_MEAN        # undo the level normalisation for the vocoder
    if vocoder is not None:
        return vocoder(mel.transpose(1, 2))
    return mel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default=os.path.join(AC, "checkpoints", "fs2_jvs.pt"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test on N utterances")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    df = pd.read_parquet(PAIRS)
    phone_vocab = {p: i + 1 for i, p in enumerate(sorted(df["phone"].unique()))}
    spk2id = {s: i for i, s in enumerate(sorted(df["spk_id"].unique()))}
    json.dump({"phones": list(phone_vocab), "speakers": list(spk2id)},
              open(os.path.join(AC, "checkpoints", "fs2_vocab.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)

    tr = UtteranceSet(df, "train", phone_vocab, spk2id)
    va = UtteranceSet(df, "val", phone_vocab, spk2id)
    if args.limit:
        tr.utts = tr.utts[: args.limit]
        va.utts = va.utts[: max(4, args.limit // 4)]
    print(f"train={len(tr)} val={len(va)} phones={len(phone_vocab)} speakers={len(spk2id)}")
    dl_tr = torch.utils.data.DataLoader(tr, batch_size=args.batch, shuffle=True,
                                        collate_fn=collate, num_workers=4)
    dl_va = torch.utils.data.DataLoader(va, batch_size=args.batch, shuffle=False,
                                        collate_fn=collate, num_workers=2)

    dev = "cpu" if args.cpu else "cuda"
    model = FastSpeech2(len(phone_vocab) + 1, len(spk2id)).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        for ph, du, f0, spk, mel, ml in dl_tr:
            ph, du, f0 = ph.to(dev), du.to(dev), f0.to(dev)
            spk, mel, ml = spk.to(dev), mel.to(dev), ml.to(dev)
            pred, dur_p, f0_p = model(ph, spk, mel_len=mel.shape[1])
            t = min(pred.shape[1], mel.shape[1])
            loss_mel = F.l1_loss(pred[:, :t], mel[:, :t])
            n = ph.shape[1]
            loss_dur = F.l1_loss(dur_p[:, :n] / 100.0, du[:, :n] / 100.0)
            v = f0[:, :n] > 0
            loss_f0 = F.l1_loss(f0_p[:, :n][v] / 50.0, f0[:, :n][v] / 50.0) if v.any() else 0.0
            loss = loss_mel + 0.1 * loss_dur + 0.1 * loss_f0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
            if nb % 100 == 0:
                print(f"  ep{ep} {nb}/{len(dl_tr)} loss={tot/nb:.3f} "
                      f"(mel {float(loss_mel):.3f})", flush=True)
        sched.step()
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for ph, du, f0, spk, mel, ml in dl_va:
                ph, du, f0 = ph.to(dev), du.to(dev), f0.to(dev)
                spk, mel = spk.to(dev), mel.to(dev)
                pred, _, _ = model(ph, spk, mel_len=mel.shape[1])
                t = min(pred.shape[1], mel.shape[1])
                vt += float(F.l1_loss(pred[:, :t], mel[:, :t]))
                vn += 1
        print(f"epoch {ep}: train {tot/max(nb,1):.3f} val_mel {vt/max(vn,1):.3f}", flush=True)
        torch.save({"model": model.state_dict(), "phone_vocab": phone_vocab,
                    "spk2id": spk2id}, args.out)
        print(f"  saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
