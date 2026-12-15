#!/usr/bin/env python3
"""Decode the user's stereo 48k shadowing recordings to 16k mono and pair them
with the parallel100 ground-truth transcripts.

File naming on disk ("录音.wav", "录音 (2).wav"...) does not sort naturally, so the
take index is parsed explicitly: 录音.wav -> 1, 录音 (N).wav -> N.
Writes my_shadowing_16k/s01.wav..s10.wav plus transcripts.json for the evaluator.
"""
import json
import os
import re
import subprocess

import numpy as np
import soundfile as sf

SRC = "/mnt/d/自研模型/accent-conversion/my_shadowing"
DST = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"
MANIFEST = "/mnt/d/自研模型/accent-conversion/clean_jvs/manifest.jsonl"
N = 10


def take_index(name):
    m = re.match(r"^录音 \((\d+)\)\.wav$", name)
    if m:
        return int(m.group(1))
    if name == "录音.wav":
        return 1
    return None


def main():
    os.makedirs(DST, exist_ok=True)

    files = []
    for name in os.listdir(SRC):
        if not name.lower().endswith(".wav"):
            continue
        idx = take_index(name)
        if idx is None:
            print(f"[skip] unrecognized name: {name}")
            continue
        files.append((idx, name))
    files.sort()
    print(f"[files] {len(files)} takes: {[f'{i}:{n}' for i, n in files]}")

    gts = []
    with open(MANIFEST, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["spk_id"] == "jvs001" and r["subset"] == "parallel100":
                gts.append(r)
    gts.sort(key=lambda r: r["utt_id"])
    gts = gts[:N]

    mapping = []
    for idx, name in files:
        src = os.path.join(SRC, name)
        out_name = f"s{idx:02d}.wav"
        out = os.path.join(DST, out_name)
        if idx > N:
            print(f"[skip] {name}: index {idx} > {N}")
            continue
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src,
               "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out]
        subprocess.run(cmd, check=True)
        y, sr = sf.read(out, dtype="float32")
        rms = float(np.sqrt(np.mean(y ** 2)))
        mapping.append({
            "take": idx,
            "source": name,
            "decoded": out_name,
            "duration": round(len(y) / sr, 3),
            "sr": sr,
            "rms": round(rms, 5),
            "gt_utt_id": gts[idx - 1]["utt_id"] if idx <= len(gts) else None,
            "gt_text": gts[idx - 1]["text"] if idx <= len(gts) else None,
        })
        print(f"[decode] {name:18} -> {out_name}  {len(y)/sr:5.2f}s  rms={rms:.5f}")

    transcripts = {m["decoded"]: m["gt_text"] for m in mapping if m["gt_text"]}
    with open(os.path.join(DST, "transcripts.json"), "w", encoding="utf-8") as f:
        json.dump(transcripts, f, ensure_ascii=False, indent=2)
    with open(os.path.join(DST, "mapping.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"\n[out] {DST}")
    print(f"[out] transcripts.json ({len(transcripts)} entries), mapping.json")


if __name__ == "__main__":
    main()
