#!/usr/bin/env python3
"""Is the F0 predictor actually good at the phone level?

Checks the predictor against ground-truth phone boundaries on native jvs001 audio:
observed per-phone F0 (from the JVS lab timestamps) vs predicted per-phone F0.
If this correlates well, the bridge's negative result is an ALIGNMENT problem,
not a model problem.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
MODEL_DIR = os.path.join(DS, "prosody_model")
JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prosody_features import phones_from_text  # noqa: E402

VOICED = set("a i u e o m n N my r y j b d g z v w".split())


def lab_phones(utt):
    out = []
    with open(os.path.join(JVS, "lab", "mon", utt + ".lab"), encoding="utf-8") as f:
        for line in f:
            a = line.split()
            if a:
                out.append((float(a[0]), float(a[1]), a[2]))
    return out


def main():
    vocab = json.load(open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(MODEL_DIR, "dur.joblib"))
    f0m = joblib.load(os.path.join(MODEL_DIR, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))
    srow = spk[spk.spk_id == "jvs001"].iloc[0]
    med = float(srow.median_f0)

    texts = json.load(open(os.path.join(AC, "my_shadowing_16k", "transcripts.json"),
                           encoding="utf-8"))
    all_obs, all_pred = [], []
    print(f"{'file':10}{'native_F0_corr':>16}{'MAE_st':>9}{'n':>5}")
    for name in sorted(texts):
        utt = f"VOICEACTRESS100_{int(name[1:3]):03d}"
        wav = os.path.join(JVS, "wav24kHz16bit", utt + ".wav")
        if not os.path.exists(wav):
            continue
        labs = lab_phones(utt)
        y, sr = sf.read(wav, dtype="float32")
        p = parselmouth.Sound(y, sampling_frequency=sr).to_pitch(
            pitch_floor=60, pitch_ceiling=200, time_step=0.01)
        f0, xs = p.selected_array["frequency"], p.xs()

        phones = phones_from_text(texts[name])
        # predicted per-phone F0 (st) using the same left-to-right scheme as the bridge
        prev = float(srow.mean_phone_ms)
        obs, pred = [], []
        for i, rec in enumerate(phones):
            feats = {
                "phone": rec["phone"],
                "prev_phone": phones[i - 1]["phone"] if i > 0 else "<s>",
                "next_phone": phones[i + 1]["phone"] if i + 1 < len(phones) else "</s>",
                "spk_id": "jvs001",
                "a_prev": rec["a_prev"], "a_cur": rec["a_cur"], "a_next": rec["a_next"],
                "f_mora": rec["f_mora"], "f_ap": rec["f_ap"],
                "j_pos": rec["j_pos"], "j_len": rec["j_len"],
                "k_cur": rec["k_cur"], "k_total": rec["k_total"],
                "k_phones": rec["k_phones"], "pos_rel": rec["pos_rel"],
                "prev_dur": prev, "is_pause": 1.0 if rec["is_pause"] else 0.0,
            }
            xc = np.array([[vocab[c].get(feats[c], 0) for c in meta["cats"]]], dtype="float32")
            xn = np.array([[feats[n] for n in meta["nums"]]], dtype="float32")
            prev = float(np.exp(dur.predict(np.column_stack([xc, xn]))[0]))
            fn = np.array([[feats[n] for n in meta["nums_f0"]]], dtype="float32")
            st = float(f0m.predict(np.column_stack([xc, fn]))[0])
            if i < len(labs) and rec["phone"] in VOICED and not rec["is_pause"]:
                s, e, _ = labs[i]
                m = (xs >= s) & (xs < e) & (f0 > 0)
                if m.sum() >= 3:
                    obs.append(float(np.mean(f0[m])))
                    pred.append(med * 2 ** (st / 12))
        if len(obs) < 5:
            continue
        o, pr = np.array(obs), np.array(pred)
        corr = float(np.corrcoef(o, pr)[0, 1])
        mae = float(np.mean(np.abs(12 * np.log2(pr / o))))
        all_obs += o.tolist()
        all_pred += pr.tolist()
        print(f"{name:10}{corr:>16.3f}{mae:>9.2f}{len(o):>5}")

    o, pr = np.array(all_obs), np.array(all_pred)
    print(f"\nPOOLED  corr={np.corrcoef(o, pr)[0,1]:.3f}  "
          f"MAE={np.mean(np.abs(12*np.log2(pr/o))):.2f} st  n={len(o)}")


if __name__ == "__main__":
    main()
