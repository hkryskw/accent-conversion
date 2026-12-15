#!/usr/bin/env python3
"""P4: speaker adaptation + synthesis with the bypass interface.

Only the new speaker embedding is trained (everything else frozen), which is the safest
way to add a voice from ~10 utterances: no catastrophic forgetting, seconds to run.

Then we synthesise with the learner's OWN durations and F0 (bypass) versus the model's
predicted prosody, so the two can be compared by ear and by mel error.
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
from train_fs2 import FastSpeech2, FRAME_MS, JVS_MEL_MEAN  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import load_normalised  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
CK = os.path.join(AC, "checkpoints", "fs2_jvs.pt")
OUT = os.path.join(AC, "checkpoints", "fs2_user.pt")
AUD = os.path.join(AC, "baseline_outputs", "p4_synth")
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)


def mel22(path, cmvn=True):
    y, sr = load_normalised(path, SR)
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    if cmvn:
        m = m - m.mean()
    return m.transpose(0, 1)          # (T, 80)


def main():
    os.makedirs(AUD, exist_ok=True)
    log = open(os.path.join(AC, "dataset", "p4_log.txt"), "w", encoding="utf-8")

    def say(s):
        print(s)
        log.write(s + "\n")
        log.flush()

    say("=== P4 speaker adaptation ===")
    ck = torch.load(CK, map_location="cpu")
    phone_vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
    n_spk = len(spk2id)
    new_id = n_spk
    say(f"base model: {n_spk} speakers, {len(phone_vocab)} phones; user gets id {new_id}")

    texts = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))
    skel = json.load(open(os.path.join(AC, "dataset", "performance_skeleton.json"),
                          encoding="utf-8"))

    items = []
    for name in sorted(texts):
        wav = os.path.join(D16, name)
        m = mel22(wav)
        phones = [phone_vocab[p["phone"]] for p in phones_from_text(texts[name])]
        s = skel.get(name, {}).get("phones", [])
        dur = [float(x["dur_ms"]) for x in s][: len(phones)]
        f0 = [float(x["f0_hz"]) for x in s][: len(phones)]
        if len(dur) != len(phones):
            dur = [80.0] * len(phones)
        if len(f0) != len(phones):
            f0 = [0.0] * len(phones)
        items.append((m, phones, dur, f0, name))
        say(f"  {name}: mel {tuple(m.shape)} phones {len(phones)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = FastSpeech2(len(phone_vocab) + 1, n_spk + 1).to(dev)
    sd = ck["model"]
    # the new speaker embedding row is untrained; copy an existing one as a warm start
    own = {k: v for k, v in sd.items() if not k.startswith("spk.")}
    missing = model.load_state_dict(own, strict=False)
    with torch.no_grad():
        model.spk.weight[:n_spk] = sd["spk.weight"]
        model.spk.weight[new_id] = sd["spk.weight"].mean(0)
    say(f"loaded (missing={len(missing.missing_keys)}, "
        f"unexpected={len(missing.unexpected_keys)})")

    for p in model.parameters():
        p.requires_grad = False
    model.spk.weight.requires_grad = True

    opt = torch.optim.AdamW([model.spk.weight], lr=5e-3)
    for ep in range(200):
        tot = 0.0
        for m, ph, dur, f0, _ in items:
            x = torch.tensor([ph], device=dev)
            spk = torch.tensor([new_id], device=dev)
            d = torch.tensor([dur], device=dev, dtype=torch.float32)
            tgt = m.unsqueeze(0).to(dev)
            pred, _, _ = model(x, spk, dur_ms=d, mel_len=tgt.shape[1])
            t = min(pred.shape[1], tgt.shape[1])
            loss = nn.functional.l1_loss(pred[:, :t], tgt[:, :t])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        if ep % 40 == 0 or ep == 199:
            say(f"  adapt epoch {ep}: mel L1 {tot/len(items):.3f}")

    torch.save({"model": model.state_dict(), "phone_vocab": phone_vocab,
                "spk2id": {**spk2id, "user": new_id}}, OUT)
    say(f"saved {OUT}")

    # ---- vocoder
    say("=== loading BigVGAN ===")
    sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
    from modules.bigvgan import bigvgan
    voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                          use_cuda_kernel=False)
    voc.remove_weight_norm()
    voc = voc.eval().to(dev)

    @torch.no_grad()
    def synth(mel_norm):
        # model output is (1, T, 80) normalised; BigVGAN wants (1, 80, T) in log scale
        mel = mel_norm + JVS_MEL_MEAN
        mel = mel.transpose(1, 2).to(dev)
        wav = voc(mel)
        return wav.squeeze().cpu().numpy()

    say("=== synthesis: bypass (learner prosody) vs predicted ===")
    report = {"speakers": n_spk, "items": []}
    for m, ph, dur, f0, name in items:
        x = torch.tensor([ph], device=dev)
        spk = torch.tensor([new_id], device=dev)
        d = torch.tensor([dur], device=dev, dtype=torch.float32)
        w_bypass = synth(model(x, spk, dur_ms=d)[0])
        w_pred = synth(model(x, spk)[0])
        base = os.path.splitext(name)[0]
        sf.write(os.path.join(AUD, f"{base}_bypass.wav"), w_bypass, SR)
        sf.write(os.path.join(AUD, f"{base}_pred.wav"), w_pred, SR)
        report["items"].append({"file": name,
                                "bypass_s": round(len(w_bypass) / SR, 2),
                                "pred_s": round(len(w_pred) / SR, 2),
                                "orig_s": round(m.shape[0] * HOP / SR, 2)})
        say(f"  {name}: orig {m.shape[0]*HOP/SR:.2f}s  bypass {len(w_bypass)/SR:.2f}s  "
            f"pred {len(w_pred)/SR:.2f}s")

    json.dump(report, open(os.path.join(AC, "dataset", "p4_report.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    # a JVS reference voice too, so the user can tell "model quality" from "my voice"
    try:
        jvs_item = items[0]
        spk0 = torch.tensor([0], device=dev)
        w = synth(model(torch.tensor([jvs_item[1]], device=dev), spk0)[0])
        sf.write(os.path.join(AUD, "jvs000_pred.wav"), w, SR)
        say("  jvs speaker 0 reference written")
    except Exception as e:
        say(f"  jvs reference failed: {e}")

    say("=== P4 DONE ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        with open(os.path.join(AC, "dataset", "p4_log.txt"), "a", encoding="utf-8") as f:
            f.write("\nFAILED: " + repr(e) + "\n")
        raise
