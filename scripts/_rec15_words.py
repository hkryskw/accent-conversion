#!/usr/bin/env python3
"""Word-level ASR for rec15."""
from faster_whisper import WhisperModel

p = "/mnt/d/自研模型/accent-conversion/samples/rec15/rec15.wav"
model = WhisperModel("/root/models/faster-whisper-large-v3", device="cpu",
                     compute_type="int8")
segs, info = model.transcribe(p, language="ja", beam_size=5, vad_filter=False,
                              word_timestamps=True)
for s in segs:
    print(f"  [{s.start:.2f}-{s.end:.2f}] {s.text}  (p={s.avg_logprob:.2f})")
    for w in s.words or []:
        print(f"      {w.start:6.2f}-{w.end:6.2f}  {w.word!r}  p={w.probability:.2f}")
