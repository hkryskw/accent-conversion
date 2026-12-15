#!/usr/bin/env python3
"""Align the 10 shadowing takes to parallel100 sentences 1-10 via CER minimisation.

Runs faster-whisper in /root/mlenv (subprocess), builds a 10x10 CER matrix against
the ground-truth transcripts, then finds the optimal assignment with Hungarian.
If the identity mapping wins by a clear margin, the take order equals sentence order.
"""
import json
import os
import subprocess
import sys
import unicodedata

import jiwer
import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
D16 = os.path.join(AC, "my_shadowing_16k")
ASR_PY = "/root/mlenv/bin/python"
ASR = os.path.join(AC, "scripts", "ac_asr.py")


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in text
                   if not unicodedata.category(ch)[0] in "PS" and not ch.isspace())


def cer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 1.0
    return 0.0 if not h else float(jiwer.cer(r, h))


def main():
    with open(os.path.join(D16, "mapping.json"), encoding="utf-8") as f:
        mapping = json.load(f)
    mapping.sort(key=lambda m: m["take"])
    wavs = [os.path.join(D16, m["decoded"]) for m in mapping]
    gts = [m["gt_text"] for m in mapping]

    asr_json = os.path.join(D16, "asr_raw.json")
    if not os.path.exists(asr_json) or "--force" in sys.argv:
        print(f"[asr] transcribing {len(wavs)} files in mlenv ...")
        proc = subprocess.run([ASR_PY, ASR, asr_json] + wavs,
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])
            raise SystemExit("ASR failed")

    with open(asr_json, encoding="utf-8") as f:
        rows = {os.path.abspath(r["path"]): r["text"] for r in json.load(f)}
    hyps = [rows[os.path.abspath(w)] for w in wavs]

    M = np.zeros((len(wavs), len(gts)))
    for i in range(len(wavs)):
        for j in range(len(gts)):
            M[i, j] = cer(gts[j], hyps[i])

    from scipy.optimize import linear_sum_assignment
    ri, cj = linear_sum_assignment(M)
    assigned = dict(zip(ri, cj))

    print(f"\n{'take':6}{'file':10}{'best_gt':>8}{'CER':>8}{'diag_CER':>10}  asr")
    identity_hits = 0
    for i, m in enumerate(mapping):
        j = assigned[i]
        diag = M[i, i]
        if j == i:
            identity_hits += 1
        flag = "" if j == i else f"  <-- shifts to gt#{j+1}"
        print(f"{m['take']:<6}{m['decoded']:10}{j+1:>8}{M[i, j]:>8.3f}{diag:>10.3f}  "
              f"{hyps[i][:46]}{flag}")

    print(f"\nidentity_mapping={identity_hits}/{len(wavs)}  "
          f"diag_CER_mean={np.mean(np.diag(M)):.4f}  "
          f"assigned_CER_mean={np.mean([M[i, assigned[i]] for i in range(len(wavs))]):.4f}")

    print("\n=== side by side (take order vs gt order) ===")
    for i, m in enumerate(mapping):
        print(f"\n[{i+1}] GT : {gts[i]}")
        print(f"    ASR: {hyps[i]}")
        print(f"    CER: {M[i, i]:.3f}")

    out = {
        "identity_mapping": identity_hits == len(wavs),
        "identity_hits": int(identity_hits),
        "diag_cer_mean": float(np.mean(np.diag(M))),
        "matrix": M.tolist(),
        "pairs": [{"take": m["take"], "file": m["decoded"], "gt_utt_id": m["gt_utt_id"],
                   "gt_text": gts[i], "asr": hyps[i], "cer_diag": float(M[i, i]),
                   "best_gt": int(assigned[i]) + 1} for i, m in enumerate(mapping)],
    }
    with open(os.path.join(D16, "alignment.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nwritten -> {os.path.join(D16, 'alignment.json')}")


if __name__ == "__main__":
    main()
