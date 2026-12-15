#!/usr/bin/env python3
"""Transcribe audio with faster-whisper-large-v3. Runs in /root/mlenv (locked env).

Usage: python ac_asr.py out.json audio1.wav audio2.wav ...
Writes JSON list of {path, text, segments, language, duration}.
GPU is used only if AC_ASR_DEVICE=cuda (default cpu to obey the VRAM guardrail).
"""
import json
import os
import sys

MODEL_DIR = "/root/models/faster-whisper-large-v3"


def main():
    out_path = sys.argv[1]
    audio_paths = sys.argv[2:]
    device = os.environ.get("AC_ASR_DEVICE", "cpu")
    compute = "float16" if device == "cuda" else "int8"

    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL_DIR, device=device, compute_type=compute)
    results = []
    for p in audio_paths:
        segments, info = model.transcribe(p, language="ja", beam_size=5, vad_filter=False)
        text = "".join(s.text for s in segments).strip()
        results.append({
            "path": p,
            "text": text,
            "language": info.language,
            "language_prob": float(info.language_probability),
            "duration": float(info.duration),
            "device": device,
        })
        print(f"[asr] {os.path.basename(p)} -> {text}", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[asr] wrote {out_path} ({len(results)} files)", flush=True)


if __name__ == "__main__":
    main()
