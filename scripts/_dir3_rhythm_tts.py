#!/usr/bin/env python3
"""Direction-3 with the LEARNER'S RHYTHM: feed VITS the original per-phone durations.

- tokens: phone + 2 accent tokens per phone (pau has none)  -> 80 tokens for this text
- durations are in mel frames (hop 256 @ 22.05 kHz -> 86.13 frames/s)
- source of durations: CTC alignment of the learner's rec16 (phone-level, includes pauses)
"""
import glob
import os
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

TEXT = "見て見て、あのさ、この飼い主は"
OUT = os.path.join(AC, "samples/rec16/dir3_rhythm")
os.makedirs(OUT, exist_ok=True)

# --- 1. learner phone spans via CTC ---
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/rec16/rec16.wav"))
spans, _ = SR.align(prep, TEXT, SR.CKPT)
learner = [(s["phone"], s["start"], s["end"]) for s in spans
           if s["start"] is not None and s["end"] is not None]
phones_learner = [(p, a, b) for (p, a, b) in learner if p != "sil"]
lead = float(phones_learner[0][1]) if phones_learner else 0.0
# trailing silence: from the last non-sil phone end to the end of the last sil span
last_sil_end = max([float(s["end"]) for s in spans if s.get("end") is not None] or [0.0])
trail = max(0.0, last_sil_end - float(phones_learner[-1][2])) if phones_learner else 0.0

# --- 2. VITS model ---
LOCAL = "/mnt/d/自研模型/espnet_models/jvs001_vits"
cfg = glob.glob(os.path.join(LOCAL, "**", "config.yaml"), recursive=True)
ck = glob.glob(os.path.join(LOCAL, "**", "*.pth"), recursive=True)
from espnet2.bin.tts_inference import Text2Speech  # noqa: E402
tts = Text2Speech(train_config=cfg[0], model_file=ck[0],
                  device="cuda" if torch.cuda.is_available() else "cpu")
tokens = tts.preprocess_fn.tokenizer.text2tokens(TEXT)
fs = tts.fs
hop = 256
fps = fs / hop

def is_numeric(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

# group tokens: phone followed by its accent tokens
groups = []
i = 0
while i < len(tokens):
    p = tokens[i]
    j = i + 1
    while j < len(tokens) and is_numeric(tokens[j]):
        j += 1
    groups.append(list(range(i, j)))
    i = j
phones_tts = [tokens[g[0]] for g in groups]
print("tokens:", len(tokens), " groups:", len(groups))
print("tts phones:", phones_tts[:12], "...", len(phones_tts))
print("learner phones:", [p for p, _, _ in phones_learner][:12], "...", len(phones_learner))
if [p for p, _, _ in phones_learner] != phones_tts:
    print("WARNING: phone sequences differ")
    print(" learner:", [p for p, _, _ in phones_learner])
    print(" tts    :", phones_tts)

# baseline predicted durations
with torch.no_grad():
    base = tts(TEXT)
pred_dur = base["duration"].detach().cpu().numpy().astype(float)
print("pred durations sum:", pred_dur.sum())


def distribute(pred, total):
    n = len(pred)
    total = max(int(round(total)), n)
    s = float(pred.sum())
    if s <= 0:
        vals = [1.0] * n
        s = float(n)
    else:
        vals = list(pred)
    raw = [v * total / s for v in vals]
    out = [max(1, int(round(v))) for v in raw]
    guard = 0
    while sum(out) < total and guard < 10000:
        k = max(range(n), key=lambda q: raw[q] - out[q])
        out[k] += 1
        guard += 1
    while sum(out) > total and guard < 20000:
        k = max(range(n), key=lambda q: out[q] - raw[q])
        if out[k] > 1:
            out[k] -= 1
            guard += 1
        else:
            break
    return out


new_dur = np.zeros(len(tokens), dtype=float)
# map groups: skips sil; pulses: pair with learner's paused phones including pause
lg = [(p, a, b) for (p, a, b) in learner if p != "sil"]
if len(lg) != len(groups):
    raise SystemExit(f"group mismatch: learner {len(lg)} vs tts {len(groups)}")
for gi, idxs in enumerate(groups):
    p, a, b = lg[gi]
    total_frames = (b - a) * fps
    seg = np.array([pred_dur[k] for k in idxs])
    new_dur[idxs] = distribute(seg, total_frames)
print("new durations sum:", new_dur.sum(), "frames =", new_dur.sum() / fps, "s",
      " + lead/trail:", lead, trail)

dur = torch.from_numpy(new_dur.astype(np.float32))
# Text2Speech.__call__ only forwards `durations` when use_teacher_forcing is on, so call
# the VITS module directly (this is exactly the branch whose generator.inference takes dur).
ids = tts.preprocess_fn("<dummy>", dict(text=TEXT))["text"]
ids_t = torch.as_tensor(ids).long()
with torch.no_grad():
    res = tts.tts.inference(text=ids_t, durations=dur)
wav = res["wav"].detach().cpu().numpy()
print("VITS with custom durations:", f"{len(wav)/fs:.3f}s", "peak", float(np.abs(wav).max()),
      "dur sum", float(res["duration"].sum()))

# pad leading/trailing silence to match the original recording's extent
n_lead = int(round(lead * fs))
n_trail = int(round(trail * fs))
wav_pad = np.concatenate([np.zeros(n_lead, dtype=wav.dtype), wav,
                          np.zeros(n_trail, dtype=wav.dtype)])
p = os.path.join(OUT, "tts_rhythm.wav")
sf.write(p, wav_pad, fs)
print(f"wrote {p}: {len(wav_pad)/fs:.3f}s (target original 4.340s)")
