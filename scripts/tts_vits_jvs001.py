#!/usr/bin/env python3
"""Off-the-shelf Japanese TTS: ESPnet VITS on JVS speaker jvs001 (male).

End-to-end text -> waveform, so no vocoder is needed. Used as the "correct
pronunciation" source in the surgery -> TTS -> Seed-VC pipeline.
"""
import os
import sys

import soundfile as sf
import torch

OUT = "/mnt/d/自研模型/accent-conversion/baseline_outputs/tts_mid"
os.makedirs(OUT, exist_ok=True)
MODEL = "espnet/kan-bayashi_jvs_jvs001_vits_accent_with_pause"
LOCAL = "/mnt/d/自研模型/espnet_models/jvs001_vits"


def main():
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL, local_dir=LOCAL)
    print("downloaded ->", path)
    import glob
    cfg = glob.glob(os.path.join(LOCAL, "**", "config.yaml"), recursive=True)
    ck = glob.glob(os.path.join(LOCAL, "**", "*.pth"), recursive=True)
    print(" config:", cfg[0] if cfg else None)
    print(" ckpt  :", ck[0] if ck else None)
    if not cfg or not ck:
        raise SystemExit("model files missing")

    from espnet2.bin.tts_inference import Text2Speech
    tts = Text2Speech(train_config=cfg[0], model_file=ck[0],
                      device="cuda" if torch.cuda.is_available() else "cpu")

    texts = {
        "mitte_correct": "うしろにみてください",
        "s10_correct": "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。",
    }
    for tag, text in texts.items():
        with torch.no_grad():
            out = tts(text)
        wav = out["wav"].cpu().numpy() if "wav" in out else None
        if wav is None:
            print(f"{tag}: VITS output has no wav field: {list(out.keys())}")
            continue
        p = os.path.join(OUT, f"{tag}.wav")
        sf.write(p, wav, tts.fs)
        print(f"{tag}: {len(wav)/tts.fs:.2f}s -> {p}")


if __name__ == "__main__":
    main()
