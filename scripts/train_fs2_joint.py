#!/usr/bin/env python3
"""Joint FastSpeech2 training per the 2026-12-13 spec.

Changes vs the previous attempt:
  * mel is normalised with GLOBAL per-band MEL_MEAN / MEL_STD (no per-utterance mean)
  * F0 is per-speaker z-scored in the log domain, with an explicit voiced/unvoiced mask
  * standard FastSpeech2 blocks: FFT encoder/decoder + variance adaptor + 5-layer post-net
  * WeightedRandomSampler so the local male recordings are ~7% of every batch
  * loss = L1(pre) + L1(post) + 0.5*MSE(log_dur) + 0.5*L1(f0_norm|voiced) + 0.2*BCE(uv)
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
import torchaudio  # noqa: E402

MEL22 = os.path.join(AC, "dataset", "mel22")
D16 = os.path.join(AC, "my_shadowing_16k")
TESTAUDIO = "/mnt/d/自研模型/test-audio"
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
FRAME_MS = HOP / SR * 1000.0
CK_DIR = os.path.join(AC, "checkpoints")


# ----------------------------------------------------------------- data helpers
def mel22_of(path):
    import soundfile as sf
    from level_norm import load_normalised
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
        f_min=0, f_max=None, power=1.0, center=False)
    y, _ = load_normalised(path, SR)
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    return m.transpose(0, 1)                     # (T, 80)


def global_mel_stats(n=200):
    rows = [json.loads(l) for l in open(os.path.join(AC, "dataset", "ctc",
                                                     "manifest.jsonl"), encoding="utf-8")]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(rows), n, replace=False)
    acc = []
    for i in idx:
        p = os.path.join(MEL22, rows[i]["utt_id"].replace("/", "_") + ".npy")
        acc.append(np.load(p).astype("float32").T)
    a = np.concatenate(acc, 0)
    return a.mean(0), a.std(0)


def user_utterances(ckpt):
    """Phones / durations / F0 for the local male recordings, via the CTC aligner."""
    from align_phones import align
    from prosody_features import phones_from_text
    items = []
    for name in sorted(os.listdir(D16)):
        if not name.endswith(".wav"):
            continue
        items.append((os.path.join(D16, name),
                      json.load(open(os.path.join(D16, "transcripts.json"),
                                     encoding="utf-8"))[name]))
    texts = {
        "後ろに見てください.wav": "うしろにみてください",
        "後ろにみってください.wav": "うしろにみってください",
        "前に進んでください.wav": "まえにすすんでください",
        "インターネットってなに1.wav": "インターネットってなに",
        "インターネットってなに2.wav": "インターネットってなに",
        "インターネットってなに3.wav": "インターネットってなに",
        "インターネットってなに4.wav": "インターネットってなに",
    }
    for n, t in texts.items():
        p = os.path.join(TESTAUDIO, n)
        if os.path.exists(p):
            items.append((p, t))

    out = []
    for path, text in items:
        spans, score = align(path, text, ckpt)
        phones, durs, f0s = [], [], []
        for s in spans:
            if s["start"] is None:
                continue
            phones.append(s["phone"])
            durs.append((s["end"] - s["start"]) * 1000)
            f0s.append(0.0)
        if not phones:
            continue
        # median F0 inside each phone
        import parselmouth
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        pit = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
            pitch_floor=60, pitch_ceiling=400, time_step=0.01)
        xs, fv = pit.xs(), pit.selected_array["frequency"]
        for i, s in enumerate(spans):
            if s["start"] is None:
                continue
            m = (xs >= s["start"]) & (xs < s["end"]) & (fv > 0)
            f0s[i] = float(np.median(fv[m])) if m.sum() >= 3 else 0.0
        out.append({"path": path, "text": text, "phones": phones,
                    "dur_ms": durs, "f0_hz": f0s})
    return out


def f0_stats_from(phones_df, user_utts):
    """Per-speaker log-F0 mean/std over voiced phonemes."""
    stats = {}
    for spk, g in phones_df[phones_df["f0_hz"] > 0].groupby("spk_id"):
        v = np.log(g["f0_hz"].values.astype(np.float64))
        stats[str(spk)] = [float(v.mean()), float(v.std() + 1e-6)]
    uv = [f for u in user_utts for f in u["f0_hz"] if f > 0]
    if uv:
        v = np.log(np.array(uv, dtype=np.float64))
        stats["user"] = [float(v.mean()), float(v.std() + 1e-6)]
    return stats


# ----------------------------------------------------------------- model
class FFTBlock(nn.Module):
    def __init__(self, hid, nhead, ffn, drop, k=9):
        super().__init__()
        self.attn = nn.MultiheadAttention(hid, nhead, dropout=drop, batch_first=True)
        self.conv = nn.Sequential(nn.Conv1d(hid, hid, k, padding=k // 2), nn.ReLU(),
                                  nn.Conv1d(hid, hid, k, padding=k // 2))
        self.n1 = nn.LayerNorm(hid)
        self.n2 = nn.LayerNorm(hid)
        self.ffn = nn.Sequential(nn.Linear(hid, ffn), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(ffn, hid))
        self.n3 = nn.LayerNorm(hid)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask=None):
        a = self.n1(x)
        a, _ = self.attn(a, a, a, key_padding_mask=mask, need_weights=False)
        x = x + self.drop(a)
        c = self.conv(self.n2(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(c)
        x = x + self.drop(self.ffn(self.n3(x)))
        return x


class ConvPred(nn.Module):
    def __init__(self, hid, out_dim, k=3, drop=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(hid, hid, k, padding=k // 2), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(hid, hid, k, padding=k // 2), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(hid, out_dim, 1))

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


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


class FS2(nn.Module):
    def __init__(self, n_phone, n_spk, mel=80, hid=384, nhead=2, ffn=1536,
                 nlayer=4, drop=0.2):
        super().__init__()
        self.emb = nn.Embedding(n_phone, hid, padding_idx=0)
        self.spk = nn.Embedding(n_spk, hid)
        self.pre = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop))
        self.enc = nn.ModuleList([FFTBlock(hid, nhead, ffn, drop) for _ in range(nlayer)])
        self.dur_pred = ConvPred(hid, 1)
        self.pitch_pred = ConvPred(hid, 2)          # [f0_norm, uv_logit]
        self.f0_emb = nn.Sequential(nn.Linear(2, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.dec = nn.ModuleList([FFTBlock(hid, nhead, ffn, drop) for _ in range(nlayer)])
        self.mel_out = nn.Linear(hid, mel)
        self.postnet = PostNet(mel)

    def encode(self, ph, spk):
        mask = ph == 0
        x = self.pre(self.emb(ph) + self.spk(spk).unsqueeze(1))
        for b in self.enc:
            x = b(x, mask)
        return x, mask

    def length_regulate(self, h, frames, mask, extra=None):
        B, T, H = h.shape
        reps = frames.clamp(min=0).long().cpu()
        total = max(int(reps.sum(1).max().item()), 1)
        idx = torch.zeros(B, total, dtype=torch.long)
        fm = torch.ones(B, total, dtype=torch.bool)
        ar = torch.arange(T)
        for b in range(B):
            r = reps[b]
            i = torch.repeat_interleave(ar, r)
            n = int(i.numel())
            idx[b, :n] = i
            fm[b, :n] = torch.repeat_interleave(mask[b].cpu(), r)
        idx = idx.to(h.device)
        z = h.gather(1, idx.unsqueeze(-1).expand(-1, -1, H))
        if extra is not None:
            E = extra.shape[-1]
            z = z + extra.gather(1, idx.unsqueeze(-1).expand(-1, -1, E))
        return z, fm.to(h.device)

    def forward(self, ph, spk, dur_ms=None, mel_len=None, f0_norm=None, uv=None):
        h, mask = self.encode(ph, spk)
        logdur = self.dur_pred(h).squeeze(-1)
        pit = self.pitch_pred(h)                     # (B,T,2)
        if dur_ms is None:
            frames = torch.exp(logdur) - 1.0
        else:
            cum = torch.cumsum(dur_ms / FRAME_MS, dim=1)
            if mel_len:
                cum = cum * (float(mel_len) / cum[:, -1:].clamp(min=1.0))
            b = torch.round(cum)
            prev = torch.cat([torch.zeros_like(b[:, :1]), b[:, :-1]], dim=1)
            frames = (b - prev).clamp(min=0.0)
        feat = torch.stack([f0_norm if f0_norm is not None else pit[..., 0],
                            uv if uv is not None else torch.sigmoid(pit[..., 1])], -1)
        z, fmask = self.length_regulate(h, frames, mask, self.f0_emb(feat))
        if mel_len:
            z, fmask = z[:, :mel_len], fmask[:, :mel_len]
        for b in self.dec:
            z = b(z, fmask)
        mel = self.mel_out(z)
        return {"mel": mel, "post": mel + self.postnet(mel), "logdur": logdur,
                "pitch": pit}


# ----------------------------------------------------------------- dataset
class JointSet(torch.utils.data.Dataset):
    def __init__(self, items, phone_vocab, spk2id, mel_mean, mel_std, is_user):
        self.items = items
        self.pv = phone_vocab
        self.s2i = spk2id
        self.mean = torch.tensor(mel_mean, dtype=torch.float32)
        self.std = torch.tensor(mel_std, dtype=torch.float32)
        self.is_user = is_user

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if it["kind"] == "jvs":
            m = np.load(it["mel"]).astype("float32").T
        else:
            m = mel22_of(it["path"]).numpy()
        m = torch.from_numpy(m)
        m = (m - self.mean) / self.std
        ph = [self.pv[p] for p in it["phones"]]
        spk = it["spk"]
        return dict(ph=torch.tensor(ph, dtype=torch.long),
                    dur=torch.tensor(it["dur_ms"], dtype=torch.float32),
                    f0=torch.tensor(it["f0_norm"], dtype=torch.float32),
                    uv=torch.tensor(it["uv"], dtype=torch.float32),
                    spk=torch.tensor(spk, dtype=torch.long),
                    mel=m)


def collate(batch):
    return dict(
        ph=nn.utils.rnn.pad_sequence([b["ph"] for b in batch], batch_first=True),
        dur=nn.utils.rnn.pad_sequence([b["dur"] for b in batch], batch_first=True),
        f0=nn.utils.rnn.pad_sequence([b["f0"] for b in batch], batch_first=True),
        uv=nn.utils.rnn.pad_sequence([b["uv"] for b in batch], batch_first=True),
        spk=torch.stack([b["spk"] for b in batch]),
        mel=nn.utils.rnn.pad_sequence([b["mel"] for b in batch], batch_first=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--user-frac", type=float, default=0.07)
    ap.add_argument("--ctc", default=os.path.join(AC, "dataset", "ctc",
                                                  "ctc_testaudio.pt"))
    ap.add_argument("--out", default=os.path.join(CK_DIR, "fs2_joint.pt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jsut-init", default=None,
                    help="path to the ESPnet JSUT checkpoint for backbone init")
    args = ap.parse_args()
    os.makedirs(CK_DIR, exist_ok=True)

    print("=== global mel statistics ===")
    mel_mean, mel_std = global_mel_stats()
    np.save(os.path.join(CK_DIR, "mel_mean.npy"), mel_mean)
    np.save(os.path.join(CK_DIR, "mel_std.npy"), mel_std)
    print(f"  mean {mel_mean.min():.2f}..{mel_mean.max():.2f}  "
          f"std {mel_std.min():.2f}..{mel_std.max():.2f}")

    df = pd.read_parquet(os.path.join(AC, "dataset", "pairs.parquet"))
    phone_vocab = {p: i + 1 for i, p in enumerate(sorted(df["phone"].unique()))}
    spk2id = {s: i for i, s in enumerate(sorted(df["spk_id"].unique()))}
    spk2id["user"] = len(spk2id)

    print("=== user utterances ===")
    utts = user_utterances(args.ctc)
    print(f"  {len(utts)} local recordings")
    f0s = f0_stats_from(df, utts)
    json.dump(f0s, open(os.path.join(AC, "dataset", "f0_stats.json"), "w"),
              ensure_ascii=False, indent=2)
    print("  f0_stats: user", [round(x, 4) for x in f0s["user"]],
          " jvs001", [round(x, 4) for x in f0s["jvs001"]],
          " jvs002", [round(x, 4) for x in f0s["jvs002"]])

    # build the JVS item list
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    def build(group):
        out = []
        for utt, g in group.groupby("utt_id", sort=False):
            g = g.sort_values("idx")
            spk = str(g["spk_id"].iloc[0])
            m, s = f0s.get(spk, [0.0, 1.0])
            f0 = g["f0_hz"].to_numpy("float32")
            uv = (f0 > 0).astype("float32")
            fn = np.where(f0 > 0, (np.log(np.maximum(f0, 1e-3)) - m) / s, 0.0)
            out.append({"kind": "jvs",
                        "mel": os.path.join(MEL22, str(utt).replace("/", "_") + ".npy"),
                        "phones": list(g["phone"]), "dur_ms": g["dur_ms"].tolist(),
                        "f0_norm": fn.astype("float32").tolist(),
                        "uv": uv.tolist(), "spk": spk2id[spk]})
        return out
    tr_items, va_items = build(tr), build(va)
    if args.limit:
        tr_items = tr_items[: args.limit]
        va_items = va_items[: max(8, args.limit // 10)]

    um, us = f0s["user"]
    for u in utts:
        f0 = np.array(u["f0_hz"], dtype="float32")
        uv = (f0 > 0).astype("float32")
        fn = np.where(f0 > 0, (np.log(np.maximum(f0, 1e-3)) - um) / us, 0.0)
        tr_items.append({"kind": "user", "path": u["path"], "phones": u["phones"],
                         "dur_ms": u["dur_ms"], "f0_norm": fn.astype("float32").tolist(),
                         "uv": uv.tolist(), "spk": spk2id["user"]})
    print(f"train {len(tr_items)} ({len(utts)} user)  val {len(va_items)}")

    ds = JointSet(tr_items, phone_vocab, spk2id, mel_mean, mel_std, True)
    w = np.ones(len(tr_items), dtype=np.float64)
    w[[i for i, it in enumerate(tr_items) if it["kind"] == "user"]] = \
        args.user_frac / (1 - args.user_frac) * (len(tr_items) - len(utts)) / max(len(utts), 1)
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(tr_items),
                                                     replacement=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, sampler=sampler,
                                     collate_fn=collate, num_workers=4, drop_last=True)
    ds_v = JointSet(va_items, phone_vocab, spk2id, mel_mean, mel_std, False)
    dl_v = torch.utils.data.DataLoader(ds_v, batch_size=args.batch, shuffle=False,
                                       collate_fn=collate, num_workers=2)

    dev = "cuda"
    model = FS2(len(phone_vocab) + 1, len(spk2id))
    if args.jsut_init and os.path.exists(args.jsut_init):
        sys.path.insert(0, SCRIPTS)
        from jsut_init import load_jsut
        load_jsut(model, args.jsut_init)
    model = model.to(dev)
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    best = 1e9

    for ep in range(args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in dl:
            ph, spk, mel = b["ph"].to(dev), b["spk"].to(dev), b["mel"].to(dev)
            dur, f0, uv = b["dur"].to(dev), b["f0"].to(dev), b["uv"].to(dev)
            with torch.amp.autocast("cuda"):
                out = model(ph, spk, dur_ms=dur, mel_len=mel.shape[1], f0_norm=f0, uv=uv)
                t = min(out["mel"].shape[1], mel.shape[1])
                l1 = F.l1_loss(out["mel"][:, :t], mel[:, :t])
                l2 = F.l1_loss(out["post"][:, :t], mel[:, :t])
                vm = (ph != 0).float()
                ld = (((out["logdur"] - torch.log1p(dur / FRAME_MS)) * vm) ** 2).sum() \
                    / vm.sum().clamp(min=1)
                vf = ((f0 > 0).float() * vm)
                lf = (((out["pitch"][..., 0] - f0) * vf).abs().sum()
                      / vf.sum().clamp(min=1))
                lu = F.binary_cross_entropy_with_logits(out["pitch"][..., 1], uv)
                loss = l1 + l2 + 0.5 * ld + 0.5 * lf + 0.2 * lu
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            nb += 1
            if nb % 100 == 0:
                print(f"  ep{ep} {nb}/{len(dl)} loss={tot/nb:.3f} "
                      f"mel_pre={l1:.3f} mel_post={l2:.3f} "
                      f"{(time.time()-t0)/nb:.2f}s/b", flush=True)
        sched.step()
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for b in dl_v:
                ph, spk, mel = b["ph"].to(dev), b["spk"].to(dev), b["mel"].to(dev)
                dur = b["dur"].to(dev)
                out = model(ph, spk, dur_ms=dur, mel_len=mel.shape[1],
                            f0_norm=b["f0"].to(dev), uv=b["uv"].to(dev))
                t = min(out["post"].shape[1], mel.shape[1])
                vt += float(F.l1_loss(out["post"][:, :t], mel[:, :t]))
                vn += 1
        vm_ = vt / max(vn, 1)
        print(f"epoch {ep}: train {tot/max(nb,1):.3f} val_post {vm_:.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "phone_vocab": phone_vocab,
                    "spk2id": spk2id, "val_post": vm_}, args.out)
        if vm_ < best:
            best = vm_
            print(f"  best so far val_post {vm_:.3f}", flush=True)
    print("done. best", best)


if __name__ == "__main__":
    main()
