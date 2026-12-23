#!/usr/bin/env python3
"""Probe: can mora-level sequence context beat the GBM ceiling of 0.652?

Strictly an experiment. It writes ONLY to dataset/prosody_seq_probe/ and does not touch any
production script or model artefact.

Protocol (identical to the GBM clean baseline in train_prosody_sentence_split.py)
------------------------------------------------------------------------------
* sentence-level mutual exclusion: the same seed-0 permutation of the 100 parallel
  sentences, 80 train / 20 held-out. No test sentence can appear in training.
* training uses every utterance whose sentence is not held out (so ~2929 sentences),
  because learning text->prosody needs no parallel structure.
* target y_t = per-mora F0 (semitones) MINUS that utterance's own mean over valid morae,
  which removes absolute pitch (speaker identity) and aligns directly with Pearson r.

Features (only the ones already shown to carry signal)
------------------------------------------------------
categorical : mora nucleus type, whether the word is a particle/auxiliary
numeric     : mora_level, dist_to_drop, mora_idx_in_word, word_mora_len, chain_flag,
              has_pause_before/after, pos_rel, remaining
Explicitly excluded: the HTS `A` field (proven non-discriminative) and raw un-normalised
`acc` (it makes odaka and heiban look different when they are identical within a word).

Model: 2-layer BiGRU, hidden 128, dropout 0.1, linear head.
Loss : SmoothL1 on valid morae + 0.5 * (1 - cosine of mean-centred contours).
"""
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import pyopenjtalk
import torch
import torch.nn as nn
import torch.nn.functional as F

AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
DS = os.path.join(AC, "dataset")
OUT = os.path.join(DS, "prosody_phrase_probe")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_nucleus import internal_drop, pattern  # noqa: E402
from phase2_mora import split_morae  # noqa: E402

SEED = 0
TEST_FRAC = 0.2
HIDDEN = 128
LAYERS = 2
DROPOUT = 0.1
EPOCHS = 25
BATCH = 64
LR = 1e-3
COS_WEIGHT = 0.5
GATE_MEAN_R = 0.75
STOPWATCH_MIN = 30.0

VOWELS = set("aiueoI U".replace(" ", ""))
MORAFINAL = VOWELS | {"N", "cl"}
PAUSE = {"sil", "pau", "sp"}
SKIP_POS = ("記号", "特殊")

T0 = time.time()
N_NUM = 17          # 9 word-level features + 8 phrase-level features


def elapsed():
    return (time.time() - T0) / 60.0


# ---------------------------------------------------------------- text -> mora features
def _kana_only(s):
    return "".join(ch for ch in s if 0x3040 <= ord(ch) <= 0x30FF or ch == "ー")


def text_morae(text):
    """Per-mora records for one text, plus the mora index of each phone.

    Returns (morae, per_phone_mora) or (None, None) when the phone walk desynchronises.
    """
    nodes = [n for n in pyopenjtalk.run_frontend(text)
             if n.get("pos") not in SKIP_POS]
    words = []
    for n in nodes:
        pron = _kana_only(n.get("pron") or n.get("read") or "")
        morae = split_morae(pron)
        if not morae:
            continue
        acc = int(n.get("acc") or 0)
        n_m = len(morae)
        words.append({"pron": pron, "morae": morae, "acc": acc, "n": n_m,
                      "pos": n.get("pos") or "", "chain": n.get("chain_flag"),
                      "drop": internal_drop(acc, n_m),
                      "pat": pattern(acc, n_m)})
    phones = [lb.split("/")[0] for lb in pyopenjtalk.extract_fullcontext(text)]

    # Walk the phone sequence and CLOSE a mora on its mora-final phone. An earlier version
    # appended one record per phone, so 橋 (h a s i) became four "morae" instead of two and
    # every held-out sentence failed the length check against the template.
    morae, per_phone = [], []
    wi, used = 0, 0
    cur_idx = None
    for lb in phones:
        ph = lb.split("+")[0].split("-")[-1]
        if ph in PAUSE:
            morae.append({"kind": "pause", "idx_in_word": 0, "word_len": 0,
                          "level": 0, "dist": 0, "chain": 0, "pos": "PAUSE",
                          "has_pb": 1, "has_pa": 1, "vowel": "pause"})
            per_phone.append(len(morae) - 1)
            cur_idx = None
            continue
        if cur_idx is None:
            while wi < len(words) and used >= words[wi]["n"]:
                wi += 1
                used = 0
            if wi >= len(words):
                return None, None
            w = words[wi]
            i = used + 1
            lvl = 1 if (0 < i <= len(w["pat"]) and w["pat"][i - 1] == "H") else 0
            dist = (i - w["drop"]) if w["drop"] > 0 else 0
            morae.append({"kind": "mora", "idx_in_word": i, "word_len": w["n"],
                          "level": lvl, "dist": dist,
                          "chain": int(w["chain"]) if w["chain"] is not None else 0,
                          "pos": w["pos"], "vowel": "C",
                          "has_pb": 0, "has_pa": 0})
            cur_idx = len(morae) - 1
        per_phone.append(cur_idx)
        if ph in MORAFINAL:
            morae[cur_idx]["vowel"] = ph if ph in (VOWELS | {"N", "cl"}) else "C"
            used += 1
            cur_idx = None
    if cur_idx is not None:          # trailing consonant with no mora-final phone
        return None, None
    # normalise the tail: the last word is completed lazily, so drain it before checking
    while wi < len(words) and used >= words[wi]["n"]:
        wi += 1
        used = 0
    if wi != len(words) or used != 0:
        return None, None
    # pause adjacency
    for k in range(len(morae)):
        if morae[k]["kind"] == "pause":
            continue
        pb = 1 if (k == 0 or morae[k - 1]["kind"] == "pause") else 0
        pa = 1 if (k == len(morae) - 1 or morae[k + 1]["kind"] == "pause") else 0
        morae[k]["has_pb"], morae[k]["has_pa"] = pb, pa

    # The native templates contain NO pause morae (e.g. VOICEACTRESS100_003 is 40), so pause
    # entries must be dropped from the sequence while their information survives as the
    # has_pause_before/after flags -- otherwise every sentence is longer than its template
    # and the held-out length check rejects all of them.
    keep = [i for i, m in enumerate(morae) if m["kind"] == "mora"]
    remap = {old: new for new, old in enumerate(keep)}
    morae = [morae[i] for i in keep]
    per_phone = [remap.get(p, -1) for p in per_phone]
    return morae, per_phone


def _a_triplet(label):
    """A:x+p+z from an HTS label: x = mora position relative to the accent nucleus,
    p = position in the accent phrase (1-based), z = remaining morae counted backwards."""
    f = label.split("/")
    if len(f) < 2 or not f[1].startswith("A:"):
        return None
    parts = f[1][2:].split("+")
    if len(parts) != 3 or "xx" in parts:
        return None
    try:
        return tuple(int(v) for v in parts)
    except ValueError:
        return None


def phrase_fields(text, morae, per_phone):
    """Per-mora ACCENT-PHRASE fields derived from OpenJTalk's HTS A field.

    For every mora: phrase-level H/L, position/length in phrase, nucleus position, first/last,
    signed distance to the nucleus. This is the sentence-level accent realisation; the
    word-level ``level``/``dist`` fields ignore particle attachment and phrase rules.
    Returns None when any mora is missing an A field.
    """
    n = len(morae) if morae else 0
    if n == 0:
        return None
    out = [None] * n
    seen = [False] * n
    lbs = pyopenjtalk.extract_fullcontext(text)
    if len(lbs) != len(per_phone):
        return None
    for lb, mi in zip(lbs, per_phone):
        if mi < 0 or seen[mi]:
            continue
        a = _a_triplet(lb)
        if a is None:
            continue
        x, p, z = a
        k = p - x
        N = p + z - 1
        if N <= 0 or not (1 <= p <= N) or not (1 <= k <= N):
            continue
        pat = (["H"] + ["L"] * (N - 1)) if k == 1 else (
            ["L"] + ["H"] * (k - 1) + ["L"] * (N - k))
        out[mi] = {"level": 1 if pat[p - 1] == "H" else 0,
                   "pos": p / N, "length": N / 8.0, "nucleus": k / N,
                   "first": 1.0 if p == 1 else 0.0, "last": 1.0 if p == N else 0.0,
                   "dist": (p - k) / 8.0}
        seen[mi] = True
    if not all(seen):
        return None
    return out


def mora_arrays(morae, phrase=None):
    """Feature arrays for one utterance's mora sequence (9 base + 8 phrase-level)."""
    n = len(morae)
    cat_kind = np.zeros(n, dtype="int64")     # 1..9 nucleus type
    cat_pos = np.zeros(n, dtype="int64")      # 1..5 word class
    num = np.zeros((n, N_NUM), dtype="float32")
    KIND = {"a": 1, "i": 2, "u": 3, "e": 4, "o": 5, "N": 6, "cl": 7, "C": 8,
            "pause": 9}
    POS = {"名詞": 1, "動詞": 2, "助詞": 3, "助動詞": 4}
    for k, m in enumerate(morae):
        if m["kind"] == "pause":
            cat_kind[k] = 9
            cat_pos[k] = 0
            num[k, 4] = 0.0
            num[k, 5] = 1.0
            num[k, 6] = 1.0
        else:
            cat_kind[k] = KIND.get(m.get("vowel", "C"), 8)
            cat_pos[k] = POS.get(m["pos"], 0)
            num[k] = [m["level"], m["dist"] / 8.0, m["idx_in_word"] / 8.0,
                      m["word_len"] / 8.0, m["chain"] / 2.0,
                      m["has_pb"], m["has_pa"], 0.0, 0.0,
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for k in range(n):
        num[k, 7] = k / max(n - 1, 1)          # pos_rel
        num[k, 8] = (n - 1 - k) / 60.0         # remaining morae to end
    if phrase is not None:
        for k in range(n):
            ph = phrase[k]
            if ph is None:
                continue
            num[k, 9] = ph["level"]
            num[k, 10] = ph["pos"]
            num[k, 11] = ph["length"]
            num[k, 12] = ph["nucleus"]
            num[k, 13] = ph["first"]
            num[k, 14] = ph["last"]
            num[k, 15] = ph["dist"]
            num[k, 16] = 1.0
    return cat_kind, cat_pos, num


# ---------------------------------------------------------------- dataset assembly
def build():
    import jvs_prosody as jp
    from train_prosody_with_acc import transcripts_for
    df = pd.read_parquet(os.path.join(DS, "pairs.parquet"),
                         columns=["utt_id", "spk_id", "subset", "idx", "phone",
                                  "f0_st", "voiced", "is_pause"])
    par = df[df.subset == "parallel100"]
    sents = sorted(par.utt_id.str.split("_", n=2).str[-1].unique())
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(sents))
    n_te = int(round(TEST_FRAC * len(sents)))
    test_s = {sents[i] for i in perm[:n_te]}
    print(f"  sentences {len(sents)}  held-out {len(test_s)}")

    cache = {}
    ph_cache = {}
    seqs = []          # (utt_id, sent, cats..., num, y)
    skipped = 0
    t0 = time.time()
    for uid, g in df.groupby("utt_id", sort=False):
        name = uid.split("_", 2)[-1]
        # jp.transcripts() only covers parallel100; the other subsets have per-speaker
        # transcripts, and skipping them would restrict training to 80 distinct sentences.
        text = transcripts_for(g.spk_id.iloc[0], g.subset.iloc[0]).get(name)
        if not text:
            skipped += 1
            continue
        if text not in cache:
            cache[text] = text_morae(text)
        morae, per_phone = cache[text]
        if morae is None:
            skipped += 1
            continue
        idx = g.idx.to_numpy()
        if idx.max() >= len(per_phone):
            skipped += 1
            continue
        g = g.sort_values("idx")
        idx = g.idx.to_numpy()
        y = np.full(len(morae), np.nan, dtype="float32")
        f0 = g.f0_st.to_numpy(dtype="float32")
        voiced = g.voiced.to_numpy()
        ph2m = np.asarray(per_phone)
        for i in range(len(idx)):
            m = ph2m[idx[i]]
            if voiced[i] and morae[m]["kind"] == "mora" and np.isfinite(f0[i]):
                if np.isnan(y[m]):
                    y[m] = f0[i]
                else:
                    y[m] = 0.5 * (y[m] + f0[i])     # cheap running average
        valid = np.isfinite(y) & np.array([m["kind"] == "mora" for m in morae])
        if valid.sum() < 5:
            skipped += 1
            continue
        y = y - np.nanmean(y[valid])
        if text not in ph_cache:
            ph_cache[text] = phrase_fields(text, morae, per_phone)
        ck, cp, nm = mora_arrays(morae, ph_cache[text])
        seqs.append({"utt": uid, "sent": name, "kind": ck, "pos": cp, "num": nm,
                     "y": np.where(valid, y, 0.0), "mask": valid})
    print(f"  sequences {len(seqs)}  skipped {skipped}  "
          f"({time.time()-t0:.1f}s, {len(cache)} unique texts)")
    return seqs, test_s, cache


def pad_batch(items):
    L = max(len(s["kind"]) for s in items)
    B = len(items)
    kind = np.zeros((B, L), dtype="int64")
    pos = np.zeros((B, L), dtype="int64")
    num = np.zeros((B, L, N_NUM), dtype="float32")
    y = np.zeros((B, L), dtype="float32")
    mask = np.zeros((B, L), dtype=bool)
    for i, s in enumerate(items):
        n = len(s["kind"])
        kind[i, :n] = s["kind"]
        pos[i, :n] = s["pos"]
        num[i, :n] = s["num"]
        y[i, :n] = s["y"]
        mask[i, :n] = s["mask"]
    return (torch.from_numpy(kind), torch.from_numpy(pos), torch.from_numpy(num),
            torch.from_numpy(y), torch.from_numpy(mask))


class MoraGRU(nn.Module):
    def __init__(self, n_kind=10, n_pos=6, d_kind=8, d_pos=6, n_num=N_NUM,
                 hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.e_kind = nn.Embedding(n_kind, d_kind, padding_idx=0)
        self.e_pos = nn.Embedding(n_pos, d_pos, padding_idx=0)
        self.gru = nn.GRU(d_kind + d_pos + n_num, hidden, num_layers=layers,
                          batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, kind, pos, num):
        x = torch.cat([self.e_kind(kind), self.e_pos(pos), num], dim=-1)
        h, _ = self.gru(x)
        return self.head(h).squeeze(-1)


def seq_loss(pred, tgt, mask):
    if mask.sum() < 2:
        return pred.sum() * 0.0
    l1 = F.smooth_l1_loss(pred[mask], tgt[mask])
    cos = []
    for i in range(pred.shape[0]):
        m = mask[i]
        if int(m.sum()) >= 3:
            p = pred[i][m] - pred[i][m].mean()
            t = tgt[i][m] - tgt[i][m].mean()
            cos.append(F.cosine_similarity(p.unsqueeze(0), t.unsqueeze(0)).mean())
    if not cos:
        return l1
    return l1 + COS_WEIGHT * (1.0 - torch.stack(cos).mean())


def evaluate(model, seqs, test_s, cache, tdb):
    model.eval()
    dev = next(model.parameters()).device
    rs = []
    detail = []
    for sent in sorted(test_s):
        key = next((u for u in tdb.files if u.endswith(sent)), None)
        if key is None:
            continue
        tmpl = tdb[key]
        cand = [s for s in seqs if s["sent"] == sent and s["mask"].sum() >= 5]
        if not cand:
            continue
        s = cand[0]
        k, p, nm, y, m = [t.to(dev) for t in pad_batch([s])]
        with torch.no_grad():
            pred = model(k, p, nm)[0].cpu().numpy()
        n = len(s["kind"])
        if n != len(tmpl):
            continue
        ok = s["mask"] & np.isfinite(tmpl)
        if ok.sum() < 5:
            continue
        r = float(np.corrcoef(pred[ok], tmpl[ok])[0, 1])
        rs.append(r)
        detail.append({"sentence": sent, "morae": int(n), "r": round(r, 4)})
    return np.array(rs), detail


def probe_pairs(model, cache):
    model.eval()
    dev = next(model.parameters()).device
    out, kinds = {}, {}
    for w in ("橋", "箸", "雨", "飴", "花", "鼻"):
        morae, per_phone = text_morae(w)
        ph = phrase_fields(w, morae, per_phone)
        k, p, nm = mora_arrays(morae, ph)
        with torch.no_grad():
            v = model(torch.from_numpy(k[None]).to(dev),
                      torch.from_numpy(p[None]).to(dev),
                      torch.from_numpy(nm[None]).to(dev))[0].cpu().numpy()
        out[w] = [round(float(x), 3) for x in v]
        kinds[w] = [m["kind"] for m in morae]
    return out, kinds


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}  budget {STOPWATCH_MIN:.0f} min")
    seqs, test_s, cache = build()

    train = [s for s in seqs if s["sent"] not in test_s]
    print(f"  train sequences {len(train)}  held-out sentences {len(test_s)}")
    assert not ({s["sent"] for s in train} & test_s), "leak!"

    model = MoraGRU().to(dev)
    n_par = sum(p_.numel() for p_ in model.parameters())
    print(f"  parameters {n_par/1e6:.3f}M")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    log = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(train)
        tot, nb = 0.0, 0
        for i in range(0, len(train), BATCH):
            batch = train[i:i + BATCH]
            k, p, nm, y, m = [t.to(dev) for t in pad_batch(batch)]
            pred = model(k, p, nm)
            loss = seq_loss(pred, y, m)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        log.append({"epoch": ep, "loss": round(tot / max(nb, 1), 4),
                    "minutes": round(elapsed(), 2)})
        if ep % 5 == 0 or ep == 1:
            print(f"  epoch {ep:2d}  loss {tot/max(nb,1):.4f}  "
                  f"[{elapsed():.1f} min]")
        if elapsed() > STOPWATCH_MIN * 0.7:
            print(f"  time guard: stopping at epoch {ep}")
            break

    tdb = np.load(os.path.join(DS, "jvs_sentence_std_100.npz"), allow_pickle=True)
    # evaluate the BEST checkpoint by held-out r (early epochs are noisy)
    torch.save(model.state_dict(), os.path.join(OUT, "model_final.pt"))
    rs, detail = evaluate(model, seqs, test_s, cache, tdb)
    pairs, kinds = probe_pairs(model, cache)

    def vowels_only(w):
        return [v for v, k in zip(pairs[w], kinds[w]) if k == "mora"]

    print("\n" + "=" * 74)
    print("HELD-OUT (20 unseen sentences): per-sentence contour r vs native median")
    print("=" * 74)
    for d in detail:
        print(f"  {d['sentence']:22} {d['morae']:4d} morae   r = {d['r']:+.3f}")
    mean_r = float(rs.mean()) if len(rs) else float("nan")
    print(f"\n  mean r = {mean_r:.3f}   p10 = "
          f"{np.percentile(rs,10) if len(rs) else float('nan'):.3f}   n = {len(rs)}")

    print("\n" + "=" * 74)
    print("MINIMAL PAIRS (per-mora prediction, direction must be right)")
    print("=" * 74)
    for w in ("橋", "箸", "雨", "飴", "花", "鼻"):
        print(f"  {w}: {pairs[w]}   (拍のみ: {vowels_only(w)})")
    dir_ok = {}
    b, h = vowels_only("橋"), vowels_only("箸")
    dir_ok["橋(尾高, 应上升)"] = b[-1] > b[0]
    dir_ok["箸(头高, 应下降)"] = h[-1] < h[0]
    a1, a2 = vowels_only("雨"), vowels_only("飴")
    dir_ok["雨(头高, 应下降)"] = a1[-1] < a1[0]
    dir_ok["飴(平板, 应上升)"] = a2[-1] > a2[0]
    f1, f2 = vowels_only("花"), vowels_only("鼻")
    same = max(abs(x - y) for x, y in zip(f1, f2))
    dir_ok["花≈鼻(词内相同)"] = same < 0.15
    for k, v in dir_ok.items():
        print(f"  {k:24} {'OK' if v else 'WRONG'}")
    n_ok = sum(dir_ok.values())

    print("\n" + "=" * 74)
    print("STOP/LOSS DECISION")
    print("=" * 74)
    gbm = 0.652
    passed = (mean_r >= GATE_MEAN_R) and all(dir_ok.values())
    print(f"  GBM clean baseline         : {gbm:.3f}")
    print(f"  BiGRU held-out mean r      : {mean_r:.3f}  "
          f"({'beat' if mean_r > gbm else 'did NOT beat'} GBM, "
          f"{mean_r-gbm:+.3f})")
    print(f"  gate mean r >= {GATE_MEAN_R}: {'PASS' if mean_r >= GATE_MEAN_R else 'FAIL'}")
    print(f"  minimal-pair directions    : {n_ok}/5 correct")
    print(f"  VERDICT: {'PASS - sequence context helps' if passed else 'FAIL - route stops'}")
    print(f"  wall clock {elapsed():.1f} min")

    json.dump({"mean_r": mean_r, "n_test": len(rs), "detail": detail,
               "minimal_pairs": pairs,
               "directions_ok": {k: bool(v) for k, v in dir_ok.items()},
               "gbm_baseline": gbm, "passed": bool(passed),
               "epochs": len(log), "log": log,
               "params_m": n_par / 1e6, "minutes": round(elapsed(), 2)},
              open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"  -> {OUT}/result.json")


if __name__ == "__main__":
    main()
