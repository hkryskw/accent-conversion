#!/usr/bin/env python3
"""Context for the upper-bound timbre number: how similar is 'user vs native' to begin
with, and does the converted output sit closer to the user or to the native speaker?"""
import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

import sys
sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.campplus.DTDNN import CAMPPlus  # noqa: E402

W = "/mnt/d/自研模型/seed-vc/checkpoints/models--funasr--campplus/snapshots"
import glob  # noqa: E402
wpath = glob.glob(W + "/*/campplus_cn_common.bin")[0]

D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"
JVS1 = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"
UB = "/mnt/d/自研模型/accent-conversion/baseline_outputs/upper_bound_noshift"

model = CAMPPlus(feat_dim=80, embedding_size=192)
model.load_state_dict(torch.load(wpath, map_location="cpu"))
model.eval().cuda()


@torch.no_grad()
def emb(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    y = torch.from_numpy(y.mean(axis=1) if y.ndim > 1 else y).unsqueeze(0)
    if sr != 16000:
        y = torchaudio.functional.resample(y, sr, 16000)
    f = kaldi.fbank(y.cuda(), num_mel_bins=80, dither=0, sample_frequency=16000)
    f = f - f.mean(dim=0, keepdim=True)
    e = model(f.unsqueeze(0))
    return torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy()


def cos(a, b):
    return float(np.dot(a, b))


print(f"{'sentence':10}{'usr~nat':>9}{'conv~usr':>10}{'conv~nat':>10}")
acc = {"usr~nat": [], "conv~usr": [], "conv~nat": []}
for i in range(1, 11):
    u = emb(f"{D16}/s{i:02d}.wav")
    n = emb(f"{JVS1}/VOICEACTRESS100_{i:03d}.wav")
    c = emb(f"{UB}/conv_s{i:02d}.wav")
    a, b, d = cos(u, n), cos(c, u), cos(c, n)
    acc["usr~nat"].append(a); acc["conv~usr"].append(b); acc["conv~nat"].append(d)
    print(f"s{i:02d}{'':6}{a:>9.3f}{b:>10.3f}{d:>10.3f}")

print()
for k, v in acc.items():
    print(f"mean {k:10} = {np.mean(v):.3f}")
