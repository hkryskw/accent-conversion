#!/usr/bin/env python3
"""Word-level timestamps for the learner recordings (runs in /root/mlenv).

faster-whisper gives word boundaries; the bridge uses them to place phones at their
real positions instead of assuming the predicted timing layout.
"""
import json
import os
import sys

MODEL_DIR = "/root/models/faster-whisper-large-v3"
D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"
OUT = os.path.join(D16, "word_timings.json")


def main():
    from faster_whisper import WhisperModel
    device = os.environ.get("AC_ASR_DEVICE", "cpu")
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(MODEL_DIR, device=device, compute_type=compute)

    out = {}
    for name in sorted(n for n in os.listdir(D16) if n.startswith("s") and n.endswith(".wav")):
        path = os.path.join(D16, name)
        segments, info = model.transcribe(path, language="ja", beam_size=5,
                                          word_timestamps=True, vad_filter=False)
        words = []
        for seg in segments:
            for w in (seg.words or []):
                words.append({"word": w.word, "start": round(w.start, 3),
                              "end": round(w.end, 3), "prob": round(w.probability, 3)})
        out[name] = {"language": info.language, "duration": round(info.duration, 3),
                     "words": words}
        print(f"[{name}] {len(words)} words, dur={info.duration:.2f}s")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("written ->", OUT)


if __name__ == "__main__":
    main()
