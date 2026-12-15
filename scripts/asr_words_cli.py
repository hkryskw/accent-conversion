#!/usr/bin/env python3
"""Word-level ASR timings for arbitrary files (runs in /root/mlenv).

Usage: /root/mlenv/bin/python asr_words_cli.py out.json a.wav b.wav ...
Writes {path: [{word,start,end}]} plus the full transcript.
"""
import json
import os
import sys

MODEL_DIR = "/root/models/faster-whisper-large-v3"


def main():
    out_path = sys.argv[1]
    files = sys.argv[2:]
    from faster_whisper import WhisperModel
    device = os.environ.get("AC_ASR_DEVICE", "cpu")
    model = WhisperModel(MODEL_DIR, device=device,
                         compute_type="float16" if device == "cuda" else "int8")
    out = {}
    for p in files:
        segs, info = model.transcribe(p, language="ja", beam_size=5,
                                      word_timestamps=True, vad_filter=False)
        words, text = [], []
        for s in segs:
            text.append(s.text)
            for w in (s.words or []):
                words.append({"word": w.word, "start": round(w.start, 3),
                              "end": round(w.end, 3)})
        out[os.path.abspath(p)] = {
            "duration": round(info.duration, 3),
            "text": "".join(text).strip(),
            "words": words,
        }
        print(f"[asr] {os.path.basename(p)}: {len(words)} words")
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("written ->", out_path)


if __name__ == "__main__":
    main()
