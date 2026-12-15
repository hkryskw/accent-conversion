#!/usr/bin/env python3
"""Validate the --wav path against the --jvs-spk path on the same audio.

If the learner path (prepare -> CTC align -> per-mora F0) is sound, running it on a JVS
speaker's own wav must reproduce roughly the r that the shipped-alignment path gives.
Big disagreement would mean the CTC alignment or the normalisation is breaking things,
and any real user recording would then be judged on a broken pipeline.
"""
import os
import subprocess
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

UTTS = ["VOICEACTRESS100_001", "VOICEACTRESS100_003", "VOICEACTRESS100_006"]
SPK = ["jvs098", "jvs100"]
JVS = jp.JVS

for u in UTTS:
    text = jp.transcripts()[u]
    print("=" * 78)
    print(f"{u}  {len(text)} chars")
    for s in SPK:
        wav = os.path.join(JVS, s, "parallel100", "wav24kHz16bit", f"{u}.wav")
        if not os.path.exists(wav):
            print(f"  {s}: missing"); continue
        # a) reference path: shipped lab/mon
        v_ref = jp.contour_from_jvs(s, u)
        # b) learner path: normalise + CTC align
        prepared = jp.prepare_learner_audio(wav)
        v_learner, score = jp.contour_from_audio(prepared, text)
        n_ref = len(v_ref) if v_ref is not None else -1
        n_lrn = len(v_learner) if v_learner is not None else -1
        print(f"  {s}: lab-path morae={n_ref}  learner-path morae={n_lrn}  "
              f"ctc_score={score:.2f}")
        if v_ref is not None and v_learner is not None and n_ref == n_lrn:
            import numpy as np
            a = v_ref - np.nanmean(v_ref)
            b = v_learner - np.nanmean(v_learner)
            ok = np.isfinite(a) & np.isfinite(b)
            r = float(np.corrcoef(a[ok], b[ok])[0, 1])
            print(f"      agreement between the two paths: r = {r:.3f}")
        else:
            print(f"      [!] cannot compare (mora count differs)")
