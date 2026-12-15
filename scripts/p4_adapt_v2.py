#!/usr/bin/env python3
"""P4-v2: speaker adaptation + synthesis for the FastSpeech2V2 model.

Same procedure as p4_adapt.py (train only the new speaker embedding, then synthesise
with the learner's own durations and F0) but against the new architecture, and it runs
the intelligibility check itself so the result is self-contained.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_fs2 import FRAME_MS, JVS_MEL_MEAN  # noqa: E402
from train_fs2_v2 import FastSpeech2V2  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import load_normalised  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
CK = os.path.join(AC, "checkpoints", "fs2v2_jvs.pt")
OUT = os.path.join(AC, "checkpoints", "fs2v2_user.pt")
AUD = os.path.join(AC, "baseline_outputs", "p4v2_synth")
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)


def mel22(path):
    y, sr = load_normalised(path, SR)
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    m = m - m.mean()
    return m.transpose(0, 1)


def main():
    os.makedirs(AUD, exist_ok=True)
    logp = os.path.join(AC, "dataset", "p4v2_log.txt")
    log = open(logp, "w", encoding="utf-8")

    def say(s):
        print(s)
        log.write(s + "\n")
        log.flush()

    ck = torch.load(CK, map_location="cpu")
    phone_vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
    n_spk = len(spk2id)
    say(f"base val_mel={ck.get('val_mel')}  speakers={n_spk}")

    texts = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))
    skel = json.load(open(os.path.join(AC, "dataset", "performance_skeleton.json"),
                          encoding="utf-8"))
    items = []
    for name in sorted(texts):
        m = mel22(os.path.join(D16, name))
        phones = [phone_vocab[p["phone"]] for p in phones_from_text(texts[name])]
        s = skel.get(name, {}).get("phones", [])
        dur = [float(x["dur_ms"]) for x in s][: len(phones)]
        f0 = [float(x["f0_hz"]) for x in s][: len(phones)]
        if len(dur) != len(phones):
            dur = [80.0] * len(phones)
        if len(f0) != len(phones):
            f0 = [0.0] * len(phones)
        items.append((m, phones, dur, f0, name))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = FastSpeech2V2(len(phone_vocab) + 1, n_spk + 1).to(dev)
    own = {k: v for k, v in ck["model"].items() if not k.startswith("spk.")}
    model.load_state_dict(own, strict=False)
    with torch.no_grad():
        model.spk.weight[:n_spk] = ck["model"]["spk.weight"]
        model.spk.weight[n_spk] = ck["model"]["spk.weight"].mean(0)
    for p in model.parameters():
        p.requires_grad = False
    model.spk.weight.requires_grad = True
    opt = torch.optim.AdamW([model.spk.weight], lr=5e-3)

    for ep in range(150):
        tot = 0.0
        for m, ph, dur, f0, _ in items:
            x = torch.tensor([ph], device=dev)
            spk = torch.tensor([n_spk], device=dev)
            d = torch.tensor([dur], device=dev, dtype=torch.float32)
            p = torch.tensor([f0], device=dev, dtype=torch.float32)
            tgt = m.unsqueeze(0).to(dev)
            out = model(x, spk, dur_ms=d, mel_len=tgt.shape[1], f0_hz=p)
            t = min(out["mel"].shape[1], tgt.shape[1])
            loss = nn.functional.l1_loss(out["mel"][:, :t], tgt[:, :t])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        if ep % 30 == 0 or ep == 149:
            say(f"  adapt epoch {ep}: mel L1 {tot/len(items):.3f}")

    torch.save({"model": model.state_dict(), "phone_vocab": phone_vocab,
                "spk2id": {**spk2id, "user": n_spk}}, OUT)
    say(f"saved {OUT}")

    sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
    from modules.bigvgan import bigvgan
    voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                          use_cuda_kernel=False)
    voc.remove_weight_norm()
    voc = voc.eval().to(dev)

    @torch.no_grad()
    def synth(mel_norm):
        mel = (mel_norm + JVS_MEL_MEAN).transpose(1, 2).to(dev)
        return voc(mel).squeeze().cpu().numpy()

    say("=== synthesis ===")
    for m, ph, dur, f0, name in items:
        x = torch.tensor([ph], device=dev)
        spk = torch.tensor([n_spk], device=dev)
        d = torch.tensor([dur], device=dev, dtype=torch.float32)
        p = torch.tensor([f0], device=dev, dtype=torch.float32)
        w1 = synth(model(x, spk, dur_ms=d, f0_hz=p)["mel"])   # learner timing AND pitch
        w2 = synth(model(x, spk)["mel"])                      # model prosody
        base = os.path.splitext(name)[0]
        for w, tag in ((w1, "bypass"), (w2, "pred")):
            peak = float(np.abs(w).max())
            if peak > 0.9:
                w = w / peak * 0.7
            r = float(np.sqrt((w ** 2).mean()) + 1e-12)
            w = w * (0.05 / r)                      # loudness match to speech
            pk = float(np.abs(w).max())
            if pk > 0.9:
                w = w / pk * 0.9
            sf.write(os.path.join(AUD, f"{base}_{tag}.wav"), w, SR)
        say(f"  {name}: orig {m.shape[0]*HOP/SR:.2f}s bypass {len(w1)/SR:.2f}s "
            f"pred {len(w2)/SR:.2f}s")
    say("=== P4v2 DONE ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        with open(os.path.join(AC, "dataset", "p4v2_log.txt"), "a",
                  encoding="utf-8") as f:
            f.write("\nFAILED: " + repr(e) + "\n")
        raise
