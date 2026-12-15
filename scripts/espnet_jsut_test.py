#!/usr/bin/env python3
"""Download the ESPnet JSUT FastSpeech2 model and run one synthesis to prove the path."""
import os
import sys

import numpy as np
import soundfile as sf
import torch

REPO = "espnet/kan-bayashi_jsut_fastspeech2"
LOCAL = "/mnt/d/自研模型/espnet_models/jsut_fastspeech2"
OUT = "/mnt/d/自研模型/accent-conversion/baseline_outputs/espnet_test"

os.makedirs(OUT, exist_ok=True)
os.makedirs(LOCAL, exist_ok=True)


def main():
    from huggingface_hub import snapshot_download
    print("=== downloading ===")
    path = snapshot_download(REPO, local_dir=LOCAL,
                             allow_patterns=["exp/tts_train_fastspeech2_raw_phn_jaconv_pyopenjtalk/*",
                                             "exp/tts_train_tacotron2_raw_phn_jaconv_pyopenjtalk/decode_tacotron2_teacher_forcing_train.loss.best/stats/*"])
    print("downloaded to", path)

    exp = os.path.join(LOCAL, "exp/tts_train_fastspeech2_raw_phn_jaconv_pyopenjtalk")
    cfg = os.path.join(exp, "config.yaml")
    ckpt = os.path.join(exp, "train.loss.ave_5best.pth")
    stats = os.path.join(LOCAL, "exp/tts_train_tacotron2_raw_phn_jaconv_pyopenjtalk",
                         "decode_tacotron2_teacher_forcing_train.loss.best/stats/train/feats_stats.npz")
    for p in (cfg, ckpt, stats):
        print(f"  {p}: {'OK' if os.path.exists(p) else 'MISSING'}")

    from espnet2.bin.tts_inference import Text2Speech
    print("=== loading model ===")
    tts = Text2Speech(config_file=cfg, model_file=ckpt, stats_file=stats,
                      device="cuda" if torch.cuda.is_available() else "cpu",
                      threshold=0.5, minlenratio=0.0, maxlenratio=0.0,
                      use_teacher_forcing=False, speed_control_alpha=1.0,
                      noise_scale=0.667, noise_scale_dur=0.8, vocoder=None)

    text = "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。"
    print("=== synthesising ===")
    with torch.no_grad():
        out = tts(text)
    mel = out["feat_gen"]
    print(f"  mel shape {tuple(mel.shape)}  (frames {mel.shape[0]}, "
          f"duration {mel.shape[0] * 300 / 24000:.2f}s)")
    np.save(os.path.join(OUT, "test_mel.npy"), mel.cpu().numpy())
    print("  saved mel ->", os.path.join(OUT, "test_mel.npy"))

    # Griffin-Lim fallback so we can hear something even without the vocoder
    import torchaudio
    inv = torchaudio.transforms.GriffinLim(n_fft=2048, hop_length=300, win_length=1200,
                                           power=1.0, n_iter=32)
    wav = inv(mel.cpu().T)
    sf.write(os.path.join(OUT, "test_griffinlim.wav"),
             (wav / (wav.abs().max() + 1e-8) * 0.7).numpy(), 24000)
    print("  saved griffin-lim wav")


if __name__ == "__main__":
    main()
