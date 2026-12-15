#!/usr/bin/env python3
"""P2: extract the learner's performance skeleton (per-phoneme duration + F0).

For each recording:
  - align the TARGET phoneme sequence onto the audio with the CTC model
  - record each phoneme's realised duration and mean/median F0
  - compare the durations with what the prosody model expects, and flag anomalies:
        duration < 35 ms      -> the phoneme was probably not pronounced (omitted mora)
        duration > 2.5x expect-> inserted vowel / stretched mora
        voiced but F0 missing -> devoiced
Outputs performance_skeleton.json + a readable report.
"""
import argparse
import json
import os
import sys

import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
D16 = os.path.join(AC, "my_shadowing_16k")
sys.path.insert(0, SCRIPTS)
from align_phones import align  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

VOWELS = set("a i u e o".split())


def f0_of(wav):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=60, pitch_ceiling=400, time_step=0.01)
    return p.xs(), p.selected_array["frequency"]


def expected_durations(text, spk="jvs001"):
    """Per-phoneme durations predicted by the JVS prosody model."""
    try:
        import joblib
        import pandas as pd
        from pitch_transfer import predict as _predict
        md = os.path.join(AC, "dataset", "prosody_model")
        vocab = json.load(open(os.path.join(md, "vocab.json"), encoding="utf-8"))
        meta = json.load(open(os.path.join(md, "meta.json"), encoding="utf-8"))
        dur = joblib.load(os.path.join(md, "dur.joblib"))
        f0m = joblib.load(os.path.join(md, "f0.joblib"))
        spk_stats = pd.read_parquet(os.path.join(AC, "dataset", "speakers.parquet"))
        preds, _ = _predict(phones_from_text(text), vocab, meta, dur, f0m, spk_stats, spk)
        return [p["dur_ms"] for p in preds]
    except Exception as e:
        print("  [warn] expected durations unavailable:", e)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(AC, "dataset", "ctc", "ctc_model_d2.pt"))
    ap.add_argument("--texts", default=os.path.join(D16, "transcripts.json"))
    ap.add_argument("--out", default=os.path.join(AC, "dataset", "performance_skeleton.json"))
    args = ap.parse_args()

    texts = json.load(open(args.texts, encoding="utf-8"))
    out = {}
    for name in sorted(texts):
        wav = os.path.join(D16, name)
        text = texts[name]
        print(f"\n=== {name} ===")
        spans, score = align(wav, text, args.ckpt)
        xs, f0 = f0_of(wav)
        exp = expected_durations(text)

        rows = []
        for i, s in enumerate(spans):
            if s["start"] is None:
                rows.append({**s, "dur_ms": 0.0, "expected_ms": None,
                             "f0_hz": 0.0, "flag": "MISSING"})
                continue
            dur_ms = (s["end"] - s["start"]) * 1000
            m = (xs >= s["start"]) & (xs < s["end"]) & (f0 > 0)
            hz = float(np.median(f0[m])) if m.sum() >= 3 else 0.0
            e = exp[i] if exp and i < len(exp) else None
            rows.append({"phone": s["phone"], "start": s["start"], "end": s["end"],
                         "dur_ms": round(dur_ms, 1),
                         "expected_ms": round(e, 1) if e else None,
                         "f0_hz": round(hz, 1), "flag": ""})

        # --- g: the learner's own tempo factor.
        # Exclude sil/pau (they are not speech) and prefer vowels, because the native
        # model's consonant durations are the least comparable across speakers.
        PAUSE = {"sil", "pau"}
        def usable(r):
            return (r["expected_ms"] and r["expected_ms"] > 10 and r["dur_ms"] > 0
                    and r["phone"] not in PAUSE)
        v_ratios = [r["dur_ms"] / r["expected_ms"] for r in rows
                    if usable(r) and r["phone"] in VOWELS]
        a_ratios = [r["dur_ms"] / r["expected_ms"] for r in rows if usable(r)]
        g = float(np.median(v_ratios if len(v_ratios) >= 5 else a_ratios)) \
            if (v_ratios or a_ratios) else 1.0

        for r in rows:
            r["tempo_ratio"] = round(g, 2)
            if r["flag"]:
                continue
            e = r["expected_ms"]
            # engineering fallback: a phoneme that the text requires but that the
            # aligner squeezed below 35 ms is almost certainly quantisation noise,
            # not a real omission -> suggest the expected duration instead.
            if r["dur_ms"] < 35 and r["phone"] not in PAUSE:
                r["flag"] = "ALIGN_NOISE"
                r["suggested_ms"] = round((e or 0) * g, 1) if e else None
                continue
            if e and e > 10:
                rel = (r["dur_ms"] / e) / max(g, 1e-3)
                if rel > 2.5:
                    r["flag"] = "LONG"
                elif rel < 0.3 and r["phone"] not in PAUSE:
                    r["flag"] = "OMITTED?"
            if not r["flag"] and r["phone"] in VOWELS and r["f0_hz"] == 0:
                r["flag"] = "DEVOICED?"

        # collapse detector: >=3 consecutive phones under 30 ms means the aligner lost
        # that region and the skeleton must not be trusted there
        run, collapse_at = 0, []
        for k, r in enumerate(rows):
            if r["dur_ms"] < 30:
                run += 1
                if run == 3:
                    collapse_at.append(round(r["start"], 2))
            else:
                run = 0

        flagged = [r for r in rows if r["flag"]]
        print(f"  phones={len(rows)} score={score:.1f} g={g:.2f} flagged={len(flagged)}"
              f" collapse_regions={collapse_at}")
        for r in flagged[:12]:
            print(f"    [{r['flag']:11}] {r['phone']:4} {r['dur_ms']:6.1f} ms"
                  f" (expect {r['expected_ms']}) F0={r['f0_hz']}")
        out[name] = {"text": text, "align_score": round(score, 2), "tempo_g": round(g, 3),
                     "phones": rows, "flagged": flagged,
                     "collapse_regions": collapse_at}

    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nwritten -> {args.out}")
    total = sum(len(v["phones"]) for v in out.values())
    fl = sum(len(v["flagged"]) for v in out.values())
    print(f"total phones={total} flagged={fl}")


if __name__ == "__main__":
    main()
