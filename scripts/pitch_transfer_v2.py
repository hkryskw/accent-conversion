#!/usr/bin/env python3
"""Bridge v3: per-phone F0 with REAL alignment.

Previous attempt (v4) placed phones by predicted timing proportions and failed
(F0 corr -0.08): the imposed contour landed on the wrong syllables. A predictor
check against native JVS boundaries showed the model itself is fine (pooled
corr 0.62), so this version fixes the alignment:

  learner audio --(faster-whisper word timings)--> word spans
  text --(pyopenjtalk tokens, matched by kana reading)--> phone spans
  phones placed inside their word's real [start, end]

Then WORLD (pyworld) replaces the F0 contour while keeping the spectral envelope,
so timbre is untouched.
"""
import argparse
import difflib
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pyopenjtalk
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
MODEL_DIR = os.path.join(DS, "prosody_model")
D16 = os.path.join(AC, "my_shadowing_16k")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prosody_features import phones_from_text  # noqa: E402

VOICED = set("a i u e o m n N my r y j b d g z v w".split())


def kana(s):
    try:
        out = pyopenjtalk.g2p(s, kana=True)
    except Exception:
        out = ""
    return "".join(ch for ch in out if ch not in "、。！？ 　「」『』・")


def token_spans(text):
    """[{start_kana, end_kana, kana, phones}] in kana-string coordinates."""
    toks = pyopenjtalk.run_frontend(text)
    spans, pos = [], 0
    for t in toks:
        surf = t.get("string", "")
        if t.get("pos") == "記号":
            continue
        k = kana(surf)
        if not k:
            continue
        ph = pyopenjtalk.g2p(surf).split()
        spans.append({"start": pos, "end": pos + len(k), "kana": k, "phones": ph})
        pos += len(k)
    return spans


def align_words_to_tokens(words, spans):
    """Match ASR words onto token spans and return contiguous token spans.

    Alignment is done on PHONE sequences, not kana: ASR transcripts frequently drop
    the long-vowel mark ー (シャンチー -> シャンチ), and those kana-count differences
    accumulate into large boundary drift late in a sentence. In phone space a long
    vowel is just another vowel, so the sequences line up.
    """
    # ASR words -> (phone, time) using an even split inside each word span
    wk = []
    for w in words:
        try:
            ph = pyopenjtalk.g2p(w["word"]).split()
        except Exception:
            ph = []
        if not ph:
            continue
        dur = max(w["end"] - w["start"], 0.01)
        for k, p in enumerate(ph):
            wk.append({"phone": p, "t": w["start"] + (k + 0.5) / len(ph) * dur})
    if not wk:
        return None

    text_phones = [p for s in spans for p in s["phones"]]
    n = len(text_phones)
    sm = difflib.SequenceMatcher(a=text_phones, b=[x["phone"] for x in wk], autojunk=False)
    pt = np.full(n, np.nan)
    for a, b_, size in sm.get_matching_blocks():
        for i in range(size):
            pt[a + i] = wk[b_ + i]["t"]
    good = ~np.isnan(pt)
    if good.sum() < 3:
        return None
    idx = np.arange(n)
    pt = np.interp(idx, idx[good], pt[good])
    pt = np.maximum.accumulate(pt)  # monotone by construction

    total = float(max(words[-1]["end"], wk[-1]["t"]))
    # token start = time of its first phone
    starts = []
    cnt = 0
    for s in spans:
        starts.append(float(pt[min(cnt, n - 1)]))
        cnt += len(s["phones"])
    b = np.array([0.0] + starts[1:] + [total], dtype=float)
    b = np.maximum.accumulate(b)
    b = np.clip(b, 0.0, total)
    b[-1] = total
    # never squeeze a token below 30 ms
    min_w = 0.03
    for i in range(1, len(b)):
        if b[i] - b[i - 1] < min_w:
            b[i] = min(b[i - 1] + min_w, total)
    b[-1] = total

    return [[float(b[i]), float(b[i + 1]), spans[i]["phones"]] for i in range(len(spans))]


def build_phone_times(token_times, preds, scale, full_phones=None):
    """Flatten token phones to a phone timeline with real word boundaries.

    Token phones (per-token g2p) do NOT include the sil/pau entries that the
    full-context sequence has, so their indices must be mapped onto the prediction
    sequence before looking up durations/F0.
    """
    tok_seq = [ph for _, _, phs in token_times for ph in phs]
    if full_phones is not None:
        sm = difflib.SequenceMatcher(a=full_phones, b=tok_seq, autojunk=False)
        b2a = {}
        for a, b, size in sm.get_matching_blocks():
            for i in range(size):
                b2a[b + i] = a + i
    else:
        b2a = {i: i for i in range(len(tok_seq))}

    times = []
    pi = 0
    for t0, t1, phones in token_times:
        n = len(phones)
        if t0 is None or n == 0:
            pi += n
            continue
        durs = []
        for k in range(n):
            ai = b2a.get(pi + k)
            durs.append(preds[ai]["dur_ms"] if ai is not None and ai < len(preds) else 1.0)
        durs = np.array(durs, dtype=float)
        durs = durs / max(durs.sum(), 1e-6)
        edges = t0 + np.concatenate([[0], np.cumsum(durs)]) * (t1 - t0)
        for k in range(n):
            ai = b2a.get(pi + k)
            times.append({"phone": phones[k], "t0": edges[k] * scale,
                          "t1": edges[k + 1] * scale,
                          "pred": preds[ai] if ai is not None and ai < len(preds) else None})
        pi += n
    return times, pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", default=os.path.join(AC, "baseline_outputs", "bridge_v3"))
    ap.add_argument("--texts", default=os.path.join(D16, "transcripts.json"))
    ap.add_argument("--timings", default=os.path.join(D16, "word_timings.json"))
    ap.add_argument("--target-spk", default="jvs001")
    ap.add_argument("--f0-base", choices=["learner", "target", "observed"], default="learner",
                    help="learner/target = absolute pitch level; observed = keep the rendered "
                         "audio's own pitch level and transfer only the contour SHAPE "
                         "(mean-centred), which avoids raising the voice")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frame-period", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="blend in log-F0: alpha=1 uses the prediction fully, "
                         "alpha=0 keeps the rendered contour (no pitch change)")
    ap.add_argument("--contour-smooth", action="store_true",
                    help="make the target contour continuous (PCHIP + low-pass) instead "
                         "of piecewise-linear through phone centres")
    ap.add_argument("--smooth-ms", type=float, default=80.0,
                    help="low-pass window for --contour-smooth (80 ms ~ 4-6 Hz)")
    ap.add_argument("--clamp-range", type=float, default=1.0,
                    help="allow the contour to exceed the decoded voice's own 3-97%% "
                         "pitch range by at most this many semitones (0 disables)")
    ap.add_argument("--range-scale", type=float, default=0.0,
                    help="0 = auto (match the speaker's own pitch spread), 1 = raw "
                         "prediction (flattens prosody), >1 = explicit expansion")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    out_dir = args.out or os.path.join(AC, "baseline_outputs", f"bridge_v5_{args.f0_base}")
    os.makedirs(out_dir, exist_ok=True)

    vocab = json.load(open(os.path.join(MODEL_DIR, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(MODEL_DIR, "dur.joblib"))
    f0m = joblib.load(os.path.join(MODEL_DIR, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(DS, "speakers.parquet"))
    target_med = float(spk[spk.spk_id == args.target_spk].median_f0.iloc[0])
    srow = spk[spk.spk_id == args.target_spk].iloc[0]

    from pitch_transfer import predict  # reuse the left-to-right predictor

    texts = json.load(open(args.texts, encoding="utf-8"))
    timings = json.load(open(args.timings, encoding="utf-8"))
    import parselmouth

    rows = []
    for name in sorted(texts):
        conv = os.path.join(args.conv_dir, f"conv_{name}")
        if not os.path.exists(conv) or name not in timings:
            print(f"[skip] {name}")
            continue
        y, sr = sf.read(conv, dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        out_dur = len(y) / sr
        orig_dur = timings[name]["duration"]
        scale = out_dur / orig_dur

        phones = phones_from_text(texts[name])
        preds, _ = predict(phones, vocab, meta, dur, f0m, spk, args.target_spk)

        spans = token_spans(texts[name])
        tt = align_words_to_tokens(timings[name]["words"], spans)
        if tt is None:
            print(f"[warn] {name}: alignment failed")
            continue
        times, used = build_phone_times(tt, preds, scale,
                                        full_phones=[p["phone"] for p in phones])

        # observed F0 of the rendered audio
        f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=args.frame_period)
        sp = pw.cheaptrick(y, f0, t, sr)
        ap_ = pw.d4c(y, f0, t, sr)

        if args.f0_base == "learner":
            src = os.path.join(D16, name)
            p = parselmouth.Sound(src).to_pitch(pitch_floor=60, pitch_ceiling=250,
                                                time_step=0.01)
            v = p.selected_array["frequency"]
            v = v[v > 0]
            base = float(np.median(v)) if v.size else 120.0
        elif args.f0_base == "observed":
            # anchor on the rendered audio's own median so the pitch level never moves
            ov = f0[f0 > 0]
            base = float(np.median(ov)) if ov.size else 120.0
        else:
            base = target_med

        # target points at phone centres (voiced phones only)
        pts_t, pts_st = [], []
        for rec in times:
            if rec["pred"] is None or rec["phone"] not in VOICED:
                continue
            pts_t.append(0.5 * (rec["t0"] + rec["t1"]))
            pts_st.append(float(rec["pred"]["f0_st"]))
        if len(pts_t) < 3:
            print(f"[warn] {name}: too few voiced phones")
            continue
        pts_st = np.array(pts_st)
        if args.f0_base == "observed":
            # shape-only transfer: remove the predicted level so the pitch never moves
            pts_st = pts_st - float(np.median(pts_st))
        pts_f = base * (2.0 ** (pts_st / 12.0))
        pts_f = np.clip(pts_f, base * 0.5, base * 2.0)
        order = np.argsort(pts_t)
        pts_t = np.array(pts_t)[order]
        pts_f = np.array(pts_f)[order]

        # frame-level predicted contour (semitones relative to the pitch baseline)
        if args.contour_smooth and len(pts_t) >= 3:
            from scipy.interpolate import PchipInterpolator
            lpts = np.log2(np.maximum(pts_f, 1e-6))
            # phone centres can collide (zero-length phones) -> PCHIP needs strict order
            ut, ul = [float(pts_t[0])], [float(lpts[0])]
            for ti, li in zip(pts_t[1:], lpts[1:]):
                if ti - ut[-1] < 1e-3:
                    ul[-1] = 0.5 * (ul[-1] + float(li))
                else:
                    ut.append(float(ti))
                    ul.append(float(li))
            if len(ut) >= 3:
                pch = PchipInterpolator(np.array(ut), np.array(ul), extrapolate=True)
                tc = np.clip(t, ut[0], ut[-1])
                pred_log = pch(tc)
                n_k = max(3, int(round(args.smooth_ms / args.frame_period)) | 1)
                kern = np.hanning(n_k)
                kern /= kern.sum()
                pad = n_k // 2
                pred_log = np.convolve(np.pad(pred_log, pad, mode="edge"), kern,
                                       mode="same")[pad:pad + len(pred_log)]
                pred_st = 12.0 * (pred_log - np.log2(base))
            else:
                pred_st = 12.0 * np.log2(np.maximum(np.interp(t, pts_t, pts_f), 1e-6) / base)
        else:
            pred_st = 12.0 * np.log2(np.maximum(np.interp(t, pts_t, pts_f), 1e-6) / base)

        # blend with the decoder's own contour, then keep it inside the speaker's range:
        # the model over-declines on clause-final particles (-6 st -> ~90 Hz, vocal fry),
        # which is what makes the voice sound out of breath.
        voiced = f0 > 0
        obs_st = np.where(voiced, 12.0 * np.log2(np.maximum(f0, 1e-6) / base), 0.0)
        a = float(np.clip(args.alpha, 0.0, 1.0))

        # Regression to the mean: an L1/GBM contour predictor under-shoots the extremes
        # (predicted spread ~2 st vs the speaker's own ~6 st). Without variance
        # restoration the imposed contour flattens the top of the pitch range and the
        # voice sounds out of breath. Rescale the prediction to the observed spread.
        if args.range_scale != 1.0 and voiced.sum() >= 10:
            pv = pred_st[voiced]
            ov = obs_st[voiced]
            sd_pred = float(np.std(pv))
            sd_obs = float(np.std(ov))
            if sd_pred > 1e-3:
                k = sd_obs / sd_pred
                if args.range_scale == 0:      # 0 = automatic
                    k = float(np.clip(k, 1.0, 3.0))
                else:
                    k = float(args.range_scale)
                pred_st = pred_st * k

        blend = a * pred_st + (1.0 - a) * obs_st
        if voiced.sum() >= 10 and args.clamp_range > 0:
            lo = float(np.percentile(obs_st[voiced], 3))
            hi = float(np.percentile(obs_st[voiced], 97))
            blend = np.clip(blend, lo - args.clamp_range, hi + args.clamp_range)
        tgt = np.where(voiced, base * (2.0 ** (blend / 12.0)), 0.0)
        tgt[~voiced] = 0.0
        y2 = pw.synthesize(tgt, sp, ap_, sr, frame_period=args.frame_period)
        sf.write(os.path.join(out_dir, f"conv_{name}"), y2.astype("float32"), sr)

        obs = float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0.0
        new = float(np.median(tgt[tgt > 0])) if (tgt > 0).any() else 0.0
        rows.append({"file": name, "base_hz": round(base, 1),
                     "observed": round(obs, 1), "target": round(new, 1),
                     "n_word_tokens": len(tt), "n_phones_used": used,
                     "n_phones_pred": len(preds), "scale": round(scale, 3)})
        print(f"{name:10} base={base:6.1f} obs={obs:6.1f} -> tgt={new:6.1f}  "
              f"tokens={len(tt)} phones_used={used}/{len(preds)}")

        if args.debug and name == sorted(texts)[0]:
            print("  first 6 phone placements:")
            for r in times[:6]:
                print(f"    {r['phone']:4} {r['t0']:.2f}-{r['t1']:.2f}s "
                      f"pred_st={r['pred']['f0_st'] if r['pred'] else None}")

    json.dump(rows, open(os.path.join(out_dir, "pitch_plan.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nout ->", out_dir)


if __name__ == "__main__":
    main()
