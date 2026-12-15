#!/usr/bin/env python3
"""Fast re-synthesis of s10 from the existing checkpoints, with all three checks:

  1. print the denormalised mel range and compare it with the real mel statistics
     (per-band mean/std, not just a scalar)
  2. peak-limit the vocoder output before saving
  3. report peak/rms so the result can be compared against the target numbers
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2 import FastSpeech2, FRAME_MS  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from level_norm import load_normalised  # noqa: E402

D16 = os.path.join(AC, "my_shadowing_16k")
MEL = os.path.join(AC, "dataset", "mel22")
AUD = os.path.join(AC, "baseline_outputs", "resynth_check")
SR, N_FFT, WIN, HOP, N_MEL = 22050, 1024, 1024, 256, 80
mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MEL,
    f_min=0, f_max=None, power=1.0, center=False)


# ---- per-band statistics of the real mel cache (the proper denormalisation basis)
def band_stats(n=150):
    rows = [json.loads(l) for l in open(os.path.join(AC, "dataset", "ctc", "manifest.jsonl"),
                                        encoding="utf-8")]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(rows), n, replace=False)
    acc = []
    for i in idx:
        p = os.path.join(MEL, rows[i]["utt_id"].replace("/", "_") + ".npy")
        acc.append(np.load(p).astype("float32").T)          # (T, 80)
    a = np.concatenate(acc, 0)
    return a.mean(0), a.std(0), a.min(), a.max()


def mel22(path):
    y, sr = load_normalised(path, SR)
    m = torch.log(mel_tf(torch.from_numpy(y).unsqueeze(0)).squeeze(0).clamp_min(1e-5))
    return m.transpose(0, 1)


def vocode_and_save(mel_norm, mean_vec, std_vec, out, use_band=False):
    # The models were trained with a SCALAR per-utterance mean subtraction
    # (mel = mel - mel.mean()), so the correct inverse is a scalar add. Per-band
    # standardisation was NOT used in training and would distort the spectrum; the
    # band statistics are printed only to show what the real mel looks like.
    if use_band:
        mel = (mel_norm * torch.as_tensor(std_vec, dtype=torch.float32,
                                          device=mel_norm.device)
               + torch.as_tensor(mean_vec, dtype=torch.float32, device=mel_norm.device))
    else:
        mel = mel_norm + float(np.mean(mean_vec))
    print(f"    mel denorm: min={float(mel.min()):.2f} max={float(mel.max()):.2f} "
          f"mean={float(mel.mean()):.2f}")
    with torch.no_grad():
        wav = voc(mel.transpose(1, 2).to(dev)).squeeze().detach().cpu().numpy()
    peak = float(np.abs(wav).max())
    print(f"    raw vocoder output: peak={peak:.3f} rms={np.sqrt((wav**2).mean()):.3f}")
    if peak > 0.9:
        wav = wav / peak * 0.7
        print("    -> peak limited to 0.70")
    # match the loudness of real speech: the model output tends to be far denser than
    # speech, so peak-only normalisation leaves it 15-20 dB too loud
    cur = float(np.sqrt((wav ** 2).mean()) + 1e-12)
    target_rms = 0.05
    wav = wav * (target_rms / cur)
    p2 = float(np.abs(wav).max())
    if p2 > 0.9:
        wav = wav / p2 * 0.9
    print(f"    -> rms matched to {target_rms} (was {cur:.3f})")
    # crest factor: speech is 12-18 dB, a buzzy signal is under 10 dB
    crest = 20 * np.log10(float(np.abs(wav).max()) / (float(np.sqrt((wav ** 2).mean())) + 1e-12))
    print(f"    crest factor = {crest:.1f} dB  (speech is typically 12-18 dB)")
    sf.write(out, wav, SR)
    y, _ = sf.read(out, dtype="float32")
    print(f"    saved {os.path.basename(out)}: peak={np.abs(y).max():.3f} "
          f"rms={np.sqrt((y**2).mean()):.3f} "
          f"({20*np.log10(np.sqrt((y**2).mean())+1e-12):.1f} dBFS)")


os.makedirs(AUD, exist_ok=True)
print("=== per-band statistics of the real 22 kHz mel ===")
mean_vec, std_vec, gmin, gmax = band_stats()
print(f"  global min={gmin:.2f} max={gmax:.2f}")
print(f"  band mean: min={mean_vec.min():.2f} max={mean_vec.max():.2f}")
print(f"  band std : min={std_vec.min():.2f} max={std_vec.max():.2f}")

ck = torch.load(os.path.join(AC, "checkpoints", "fs2_user.pt"), map_location="cpu")
phone_vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
user_id = spk2id["user"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = FastSpeech2(len(phone_vocab) + 1, len(spk2id))
own = {k: v for k, v in ck["model"].items() if not k.startswith("spk.")}
model.load_state_dict(own, strict=False)
with torch.no_grad():
    model.spk.weight[:] = ck["model"]["spk.weight"]
model = model.to(dev).eval()

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.bigvgan import bigvgan  # noqa: E402
voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                      use_cuda_kernel=False)
voc.remove_weight_norm()
voc = voc.eval().to(dev)

text = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))["s10.wav"]
skel = json.load(open(os.path.join(AC, "dataset", "performance_skeleton.json"),
                      encoding="utf-8"))["s10.wav"]["phones"]
phones = [phone_vocab[p["phone"]] for p in phones_from_text(text)]
dur = [float(x["dur_ms"]) for x in skel][: len(phones)]
if len(dur) != len(phones):
    dur = [80.0] * len(phones)

print("\n=== s10 bypass (learner durations) ===")
with torch.no_grad():
    out = model(torch.tensor([phones], device=dev),
                torch.tensor([user_id], device=dev),
                dur_ms=torch.tensor([dur], device=dev, dtype=torch.float32))[0]
vocode_and_save(out, mean_vec, std_vec, os.path.join(AUD, "s10_bypass.wav"))

print("\n=== s10 pred (model prosody) ===")
with torch.no_grad():
    out = model(torch.tensor([phones], device=dev),
                torch.tensor([user_id], device=dev))[0]
vocode_and_save(out, mean_vec, std_vec, os.path.join(AUD, "s10_pred.wav"))

print("\n=== reference: real mel vocoded (upper bound of this vocoder) ===")
real = mel22(os.path.join(D16, "s10.wav"))
vocode_and_save(real.unsqueeze(0), mean_vec, std_vec,
                os.path.join(AUD, "s10_realmel.wav"))
