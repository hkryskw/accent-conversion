#!/usr/bin/env python3
"""ASR the native jvs001 sentences themselves: the absolute CER floor for this test set."""
import json
import os
import subprocess
import unicodedata

import jiwer

AC = "/mnt/d/自研模型/accent-conversion"
D16 = os.path.join(AC, "my_shadowing_16k")
JVS1 = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"
ASR = os.path.join(AC, "scripts", "ac_asr.py")
OUT = os.path.join(AC, "baseline_outputs", "asr_native_jvs001.json")


def normalize(text):
    t = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in t if not unicodedata.category(ch)[0] in "PS" and not ch.isspace())


def main():
    with open(os.path.join(D16, "transcripts.json"), encoding="utf-8") as f:
        trans = json.load(f)

    wavs = [os.path.join(JVS1, f"VOICEACTRESS100_{i:03d}.wav") for i in range(1, 11)]
    proc = subprocess.run(["/root/mlenv/bin/python", ASR, OUT] + wavs,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-1500:])
        raise SystemExit("ASR failed")
    with open(OUT, encoding="utf-8") as f:
        hyp = {os.path.basename(r["path"]): r["text"] for r in json.load(f)}

    cers = []
    print(f"{'sentence':22}{'CER':>8}  asr")
    for i in range(1, 11):
        key = f"s{i:02d}.wav"
        gt = trans[key]
        h = hyp[f"VOICEACTRESS100_{i:03d}.wav"]
        c = float(jiwer.cer(normalize(gt), normalize(h))) if normalize(h) else 1.0
        cers.append(c)
        print(f"{key:22}{c:>8.3f}  {h[:44]}")
    print(f"\nmean native CER (floor) = {sum(cers)/len(cers):.4f}")


if __name__ == "__main__":
    main()
