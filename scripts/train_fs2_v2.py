#!/usr/bin/env python3
"""P3-v2: standard FastSpeech2 (Transformer + variance adaptor + post-net).

Replaces the conv-only model that plateaued at val_mel 0.776:
  * Transformer encoder / decoder (4+4 layers, 256 hidden)   -> long-range prosody
  * separate duration / pitch predictors (variance adaptor)   -> accurate control
  * post-net                                                  -> mel detail
  * ~20M parameters

The external-prosody BYPASS is preserved: at inference `dur_ms` and `f0_hz` can be fed
straight into the length regulator, skipping both predictors.
"""
import argparse
import json
import math
import os
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_fs2 import UtteranceSet, collate, FRAME_MS, JVS_MEL_MEAN  # noqa: E402


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=8000, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(x + self.pe[:, : x.size(1)])


class ConvPredictor(nn.Module):
    def __init__(self, hid, k=3, drop=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(hid, hid, k, padding=k // 2), nn.ReLU(),
            nn.Dropout(drop),
            nn.Conv1d(hid, hid, k, padding=k // 2), nn.ReLU(),
            nn.Dropout(drop),
            nn.Conv1d(hid, 1, 1),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(1)


class PostNet(nn.Module):
    def __init__(self, mel=80, hid=256, n=5):
        super().__init__()
        layers = [nn.Conv1d(mel, hid, 5, padding=2), nn.Tanh()]
        for _ in range(n - 2):
            layers += [nn.Conv1d(hid, hid, 5, padding=2), nn.Tanh()]
        layers += [nn.Conv1d(hid, mel, 5, padding=2)]
        self.net = nn.Sequential(*layers)

    def forward(self, m):
        return self.net(m.transpose(1, 2)).transpose(1, 2)


class FastSpeech2V2(nn.Module):
    def __init__(self, n_phone, n_spk, mel_dim=80, hid=256, nlayers=4, nhead=2,
                 ffn=1024, drop=0.2):
        super().__init__()
        self.emb = nn.Embedding(n_phone, hid, padding_idx=0)
        self.spk = nn.Embedding(n_spk, hid)
        self.pre = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop))
        self.pos = PositionalEncoding(hid, dropout=drop)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hid, nhead, ffn, drop, batch_first=True), nlayers)
        self.dur_pred = ConvPredictor(hid)
        self.pitch_pred = ConvPredictor(hid)
        # F0 CONDITIONING. Without this the model only predicts pitch for its own loss
        # and never uses it, so the rendered voice arbitrarily came out an octave low
        # (73 Hz for a 127 Hz speaker). The per-phoneme F0 is projected and added to the
        # length-regulated states, so inference can inject the learner's real pitch.
        self.f0_proj = nn.Sequential(nn.Linear(2, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.dec_pos = PositionalEncoding(hid, dropout=drop)
        # A standard FastSpeech2 decoder is a self-attention stack over the expanded
        # sequence. Using nn.TransformerDecoder(z, z) doubled the quadratic cost for no
        # benefit (self-attention and cross-attention on the same 700-frame tensor).
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hid, nhead, ffn, drop, batch_first=True), nlayers)
        self.mel_out = nn.Linear(hid, mel_dim)
        self.postnet = PostNet(mel_dim)

    def encode(self, phones, spk):
        mask = phones == 0
        x = self.pre(self.emb(phones) + self.spk(spk).unsqueeze(1))
        x = self.pos(x)
        return self.encoder(x, src_key_padding_mask=mask)

    def length_regulate(self, h, frames, phone_mask, extra=None):
        """Expand phoneme states to frames with a SINGLE GPU gather.

        The naive implementation (expand + cat per phoneme per sample) issued thousands
        of tiny kernels and dominated the whole training step: 714 ms of a 1.2 s batch,
        versus 24 ms for the decoder itself.
        """
        B, T, H = h.shape
        reps = frames.clamp(min=0).long().cpu()
        total = int(reps.sum(1).max().item()) if B else 0
        total = max(total, 1)
        idx = torch.zeros(B, total, dtype=torch.long)
        fm = torch.ones(B, total, dtype=torch.bool)
        ar = torch.arange(T)
        for b in range(B):
            r = reps[b]
            i = torch.repeat_interleave(ar, r)
            n = int(i.numel())
            idx[b, :n] = i
            fm[b, :n] = torch.repeat_interleave(phone_mask[b].cpu(), r)
        idx = idx.to(h.device)
        z = h.gather(1, idx.unsqueeze(-1).expand(-1, -1, H))
        if extra is not None:
            E = extra.shape[-1]
            z = z + extra.gather(1, idx.unsqueeze(-1).expand(-1, -1, E))
        return z, fm.to(h.device)

    def forward(self, phones, spk, dur_ms=None, mel_len=None, f0_hz=None):
        h = self.encode(phones, spk)
        phone_mask = phones == 0
        logdur = self.dur_pred(h)
        pitch = self.pitch_pred(h)
        if dur_ms is None:
            frames = torch.exp(logdur) - 1.0
        else:
            frames = frames_from_dur(dur_ms, mel_len)
        # pitch conditioning: use the supplied F0 when given (bypass), otherwise the
        # model's own prediction (pred mode)
        if f0_hz is None:
            feat = torch.stack([pitch, torch.ones_like(pitch)], dim=-1)
        else:
            feat = pitch_feat(f0_hz)
        z, fmask = self.length_regulate(h, frames.round(), phone_mask,
                                        extra=self.f0_proj(feat))
        if mel_len:
            z = z[:, :mel_len]
            fmask = fmask[:, :mel_len]
        z = self.dec_pos(z)
        y = self.decoder(z, src_key_padding_mask=fmask)
        mel = self.mel_out(y)
        post = mel + self.postnet(mel)
        return {"mel": mel, "post": post, "logdur": logdur, "pitch": pitch}


def frames_from_dur(dur_ms, mel_len=None):
    """Per-phoneme frame counts WITHOUT accumulated rounding drift.

    Rounding each phoneme's duration independently lets the rounding error pile up
    (+-0.5 frame per phoneme, i.e. half a second over a long sentence), which silently
    misaligns the prediction and the target. We round the CUMULATIVE boundary instead
    and take differences, and we rescale so the total matches the mel length exactly.
    """
    cum = torch.cumsum(dur_ms / FRAME_MS, dim=1)          # (B, T)
    if mel_len is not None:
        total = cum[:, -1:].clamp(min=1.0)
        cum = cum * (float(mel_len) / total)
    b = torch.round(cum)
    prev = torch.cat([torch.zeros_like(b[:, :1]), b[:, :-1]], dim=1)
    return (b - prev).clamp(min=0.0)


def dur_target(dur_ms):
    return torch.log1p(dur_ms / FRAME_MS)


def pitch_target(f0_hz):
    # semitones relative to 100 Hz; unvoiced stays 0 and is masked out of the loss
    f = f0_hz.clamp(min=1.0)
    return 12.0 * torch.log2(f / 100.0)


def pitch_feat(f0_hz):
    """2-D per-phoneme pitch feature: [semitones re 100 Hz, voiced flag]."""
    voiced = (f0_hz > 0).float()
    st = 12.0 * torch.log2(f0_hz.clamp(min=1.0) / 100.0)
    return torch.stack([st * voiced, voiced], dim=-1)


class RamSet(torch.utils.data.Dataset):
    """Preload every utterance into RAM (float16).

    Reading 11k .npy files per epoch from the 9p mount was the actual bottleneck: the
    GPU sat idle between batches. The whole cache is ~1.4 GB, so it simply fits.
    """

    def __init__(self, base, tag=""):
        self.items = []
        t0 = time.time()
        for i in range(len(base)):
            ph, du, f0, spk, mel = base[i]
            self.items.append((ph, du, f0, spk, mel.to(torch.float16)))
            if (i + 1) % 2000 == 0:
                print(f"  preload {tag} {i+1}/{len(base)} {time.time()-t0:.0f}s", flush=True)
        print(f"  preloaded {tag}: {len(self.items)} utts in {time.time()-t0:.0f}s",
              flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ph, du, f0, spk, mel = self.items[i]
        return ph, du, f0, spk, mel.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--out", default=os.path.join(AC, "checkpoints", "fs2v2_jvs.pt"))
    args = ap.parse_args()

    df = pd.read_parquet(os.path.join(AC, "dataset", "pairs.parquet"))
    phone_vocab = {p: i + 1 for i, p in enumerate(sorted(df["phone"].unique()))}
    spk2id = {s: i for i, s in enumerate(sorted(df["spk_id"].unique()))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"phones": list(phone_vocab), "speakers": list(spk2id)},
              open(os.path.join(AC, "checkpoints", "fs2_vocab.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)

    tr = UtteranceSet(df, "train", phone_vocab, spk2id)
    va = UtteranceSet(df, "val", phone_vocab, spk2id)
    if args.limit:
        tr.utts = tr.utts[: args.limit]
        va.utts = va.utts[: max(4, args.limit // 4)]
    print(f"train={len(tr)} val={len(va)} phones={len(phone_vocab)} speakers={len(spk2id)}")

    tr = RamSet(tr, "train")
    va = RamSet(va, "val")

    dl_tr = torch.utils.data.DataLoader(tr, batch_size=args.batch, shuffle=True,
                                        collate_fn=collate, num_workers=0, drop_last=True)
    dl_va = torch.utils.data.DataLoader(va, batch_size=args.batch, shuffle=False,
                                        collate_fn=collate, num_workers=0)

    dev = "cpu" if args.cpu else "cuda"
    model = FastSpeech2V2(len(phone_vocab) + 1, len(spk2id)).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    amp = (dev == "cuda") and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"amp={amp}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    best = 1e9

    for ep in range(args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for ph, du, f0, spk, mel, ml in dl_tr:
            ph, du, f0 = ph.to(dev), du.to(dev), f0.to(dev)
            spk, mel = spk.to(dev), mel.to(dev)
            with torch.amp.autocast("cuda", enabled=amp):
                out = model(ph, spk, mel_len=mel.shape[1], f0_hz=f0)
                t = min(out["mel"].shape[1], mel.shape[1])
                l_mel = F.l1_loss(out["mel"][:, :t], mel[:, :t]) + \
                    F.l1_loss(out["post"][:, :t], mel[:, :t])
                vm = (ph != 0).float()
                l_dur = (((out["logdur"] - dur_target(du)) * vm).abs().sum()
                         / vm.sum().clamp(min=1))
                vf = (f0 > 0).float() * vm
                l_pitch = (((out["pitch"] - pitch_target(f0)) * vf).abs().sum()
                           / vf.sum().clamp(min=1))
                loss = l_mel + 0.1 * l_dur + 0.1 * l_pitch
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            nb += 1
            if nb % 100 == 0:
                print(f"  ep{ep} {nb}/{len(dl_tr)} loss={tot/nb:.3f} mel={(l_mel/2):.3f} "
                      f"{(time.time()-t0)/nb:.2f}s/b", flush=True)
        sched.step()

        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp):
            for ph, du, f0, spk, mel, ml in dl_va:
                ph, du, f0 = ph.to(dev), du.to(dev), f0.to(dev)
                spk, mel = spk.to(dev), mel.to(dev)
                out = model(ph, spk, mel_len=mel.shape[1], f0_hz=f0)
                t = min(out["mel"].shape[1], mel.shape[1])
                vt += float(F.l1_loss(out["mel"][:, :t], mel[:, :t]))
                vn += 1
        vm = vt / max(vn, 1)
        print(f"epoch {ep}: train {tot/max(nb,1):.3f} val_mel {vm:.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if vm < best:
            best = vm
            torch.save({"model": model.state_dict(), "phone_vocab": phone_vocab,
                        "spk2id": spk2id, "val_mel": vm}, args.out)
            print(f"  saved {args.out} (val {vm:.3f})", flush=True)
    print("done. best val", best)


if __name__ == "__main__":
    main()
