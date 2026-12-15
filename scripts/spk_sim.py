#!/usr/bin/env python3
"""Speaker-embedding similarity (CAMPPlus) for converted vs reference vs source.

Gives an objective answer to "does the output keep my timbre or adopt the reference's".
Runs in /root/ac-env.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
SEARCH = [
    "/mnt/d/自研模型/seed-vc/checkpoints/**/campplus_cn_common.bin",
    "/root/.cache/huggingface/hub/**/campplus_cn_common.bin",
]


def find_weights():
    for pat in SEARCH:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    raise SystemExit("campplus_cn_common.bin not found")


class Embedder:
    def __init__(self, device="cuda"):
        from modules.campplus.DTDNN import CAMPPlus
        self.device = device
        self.model = CAMPPlus(feat_dim=80, embedding_size=192)
        self.model.load_state_dict(torch.load(find_weights(), map_location="cpu"))
        self.model.eval().to(device)

    @torch.no_grad()
    def __call__(self, path):
        # torchaudio>=2.11 routes load() through torchcodec; use soundfile instead
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32")
        y = torch.from_numpy(y)
        if y.ndim > 1:
            y = y.mean(dim=1)
        y = y.unsqueeze(0)
        if sr != 16000:
            y = torchaudio.functional.resample(y, sr, 16000)
        feat = kaldi.fbank(y.to(self.device), num_mel_bins=80, dither=0,
                           sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = self.model(feat.unsqueeze(0))
        return torch.nn.functional.normalize(emb, dim=-1)[0].cpu().numpy()


def cos(a, b):
    return float(np.dot(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True,
                    help="dirs with conv_*.wav")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--ref", default=None,
                    help="single reference wav compared against every output")
    ap.add_argument("--ref-dir", default=None,
                    help="per-utterance reference dir (ref file = same basename as source)")
    ap.add_argument("--native-dir", default=None,
                    help="optional second reference dir (e.g. native source timbre)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = Embedder(dev)
    ref_e = emb(args.ref) if args.ref else None
    src_e = {os.path.basename(p): emb(p) for p in args.sources}

    rows = []
    for root in args.roots:
        for wav in sorted(glob.glob(os.path.join(root, "conv_*.wav"))):
            base = os.path.basename(wav)
            key = base.replace("conv_", "").rsplit(".", 1)[0] + ".wav"
            e = emb(wav)
            row = {
                "group": os.path.basename(os.path.dirname(wav)),
                "file": wav,
                "source": key,
                "cos_to_reference": round(cos(e, ref_e), 4) if ref_e is not None else None,
                "cos_to_source": round(cos(e, src_e[key]), 4) if key in src_e else None,
            }
            if args.ref_dir:
                p = os.path.join(args.ref_dir, key)
                row["cos_to_reference"] = round(cos(e, emb(p)), 4) if os.path.exists(p) else None
            if args.native_dir:
                p = os.path.join(args.native_dir, key)
                row["cos_to_native"] = round(cos(e, emb(p)), 4) if os.path.exists(p) else None
            rows.append(row)

    print(f"{'group':22}{'source':20}{'cos_ref':>9}{'cos_src':>9}")
    for r in rows:
        print(f"{r['group']:22}{r['source']:20}{r['cos_to_reference']:>9}{r['cos_to_source']:>9}")

    # group means
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    print()
    print(f"{'group':22}{'mean_cos_ref':>13}{'mean_cos_src':>13}")
    means = {}
    for g, rs in groups.items():
        m_ref = float(np.mean([x["cos_to_reference"] for x in rs]))
        m_src = float(np.mean([x["cos_to_source"] for x in rs if x["cos_to_source"] is not None]))
        means[g] = {"mean_cos_ref": round(m_ref, 4), "mean_cos_src": round(m_src, 4)}
        print(f"{g:22}{m_ref:>13.4f}{m_src:>13.4f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"reference": args.ref, "rows": rows, "group_means": means},
                      f, ensure_ascii=False, indent=2)
        print("\nwritten ->", args.out)


if __name__ == "__main__":
    main()
