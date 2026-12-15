#!/usr/bin/env python3
"""Run ESPnet JSUT FastSpeech2 with a locally patched config.

The shipped config embeds absolute paths to the authors' normalisation statistics,
so we rewrite them to point at the downloaded ones before constructing the model.
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

REPO = "espnet/kan-bayashi_jsut_fastspeech2"
LOCAL = "/mnt/d/自研模型/espnet_models/jsut_fastspeech2"
OUT = "/mnt/d/自研模型/accent-conversion/baseline_outputs/espnet_test"
STATS_DIR = os.path.join(LOCAL, "exp/tts_train_tacotron2_raw_phn_jaconv_pyopenjtalk",
                         "decode_tacotron2_teacher_forcing_train.loss.best/stats/train")
os.makedirs(OUT, exist_ok=True)


def local_config():
    exp = os.path.join(LOCAL, "exp/tts_train_fastspeech2_raw_phn_jaconv_pyopenjtalk")
    with open(os.path.join(exp, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, fname in (("normalize_conf", "feats_stats.npz"),
                       ("pitch_normalize_conf", "pitch_stats.npz"),
                       ("energy_normalize_conf", "energy_stats.npz")):
        if key in cfg and isinstance(cfg[key], dict):
            cfg[key]["stats_file"] = os.path.join(STATS_DIR, fname)
    out = os.path.join(exp, "config_local.yaml")
    yaml.safe_dump(cfg, open(out, "w", encoding="utf-8"), allow_unicode=True)
    print("patched config ->", out)
    for key in ("normalize_conf", "pitch_normalize_conf", "energy_normalize_conf"):
        if key in cfg:
            p = cfg[key].get("stats_file")
            print(f"  {key}: {os.path.exists(p) if p else '-'}")
    return out, os.path.join(exp, "train.loss.ave_5best.pth")


def main():
    cfg, ckpt = local_config()
    from espnet2.bin.tts_inference import Text2Speech
    print("=== loading model ===")
    tts = Text2Speech(train_config=cfg, model_file=ckpt,
                      device="cuda" if torch.cuda.is_available() else "cpu",
                      vocoder_config=None, vocoder_file=None)
    text = "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。"
    print("=== synthesising ===")
    with torch.no_grad():
        out = tts(text)
    mel = out["feat_gen"]
    print(f"  mel {tuple(mel.shape)}  ~{mel.shape[0]*300/24000:.2f}s")
    np.save(os.path.join(OUT, "test_mel.npy"), mel.cpu().numpy())

    import torchaudio
    inv = torchaudio.transforms.GriffinLim(n_fft=2048, hop_length=300, win_length=1200,
                                           power=1.0, n_iter=32)
    wav = inv(mel.cpu().T)
    wav = wav / (wav.abs().max() + 1e-8) * 0.7
    sf.write(os.path.join(OUT, "test_griffinlim.wav"), wav.numpy(), 24000)
    print("  saved", os.path.join(OUT, "test_griffinlim.wav"))


if __name__ == "__main__":
    main()
