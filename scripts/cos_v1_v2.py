#!/usr/bin/env python3
"""cos(V1 output, learner) + cos(V2 output, learner) on the same input."""
import sys

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.campplus.DTDNN import CAMPPlus  # noqa: E402
import glob  # noqa: E402

cands = (glob.glob("/mnt/d/自研模型/seed-vc/checkpoints/**/campplus_cn_common.bin",
                   recursive=True)
         + glob.glob("/root/.cache/huggingface/hub/**/campplus_cn_common.bin", recursive=True))
W = cands[0]
model = CAMPPlus(feat_dim=80, embedding_size=192)
model.load_state_dict(torch.load(W, map_location="cpu"))
model.eval().cuda()


@torch.no_grad()
def emb(p):
    import soundfile as sf
    y, sr = sf.read(p, dtype="float32")
    y = torch.from_numpy(y.mean(axis=1) if y.ndim > 1 else y).unsqueeze(0)
    if sr != 16000:
        y = torchaudio.functional.resample(y, sr, 16000)
    f = kaldi.fbank(y.cuda(), num_mel_bins=80, dither=0, sample_frequency=16000)
    f = f - f.mean(dim=0, keepdim=True)
    e = model(f.unsqueeze(0))
    return torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy()


O = "/mnt/d/自研模型/accent-conversion/test_inbox/out"
ref = emb(f"{O}/massugu-test_raw.wav")
for name in ("massugu_keep_v1.wav", "massugu_repair_v1.wav", "massugu_v1_gated.wav",
             "massugu_gate20.wav"):
    try:
        print(f"{name:26} cos={float(np.dot(emb(f'{O}/{name}'), ref)):.3f}")
    except Exception as e:
        print(name, "ERR", e)
