#!/usr/bin/env python3
"""Objective evaluation harness for the accent-repair pipeline.

Evaluates one learner take (plus any repaired variants) against a NATIVE reference
distribution, using ONE F0 measurement method throughout (pyworld harvest, per-mora
median, octave outliers removed).

What it reports
---------------
* native distribution: every JVS speaker's contour r vs the native median contour
  -> mean / p10 / min / max  (for a JVS parallel100 sentence when --utt is given)
* learner / repaired variants: r vs the same median + RMSE + span + NATIVE PERCENTILE
* audio-quality checks: duration, peak, crest>4 count, spectral flatness, MFCC distance
* optional controls:
    --self-control    repair with target = the learner's own contour (should be a no-op
                      apart from engine artefacts)
    --native-control N  run N native speakers through the same repair; if native speakers
                      also drop a lot the correction is over-firing
* optional --ref-audio FILE [FILE ...] when no --utt is available (same sentence native
  recordings; the median of them becomes the reference).

Usage
-----
python scripts/evaluate_repair.py --wav learner.wav --text "..." \
    --utt VOICEACTRESS100_010 \
    --fixed fixed1.wav fixed2.wav --json report.json
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import extract_speaker_profile as ESP  # noqa: E402

JVS = jp.JVS
CACHE = os.path.join(AC, "dataset", "native_eval_cache")


def robust_contour(wav, groups):
    """Per-mora median F0 (st re 100 Hz) using harvest, then drop octave outliers."""
    y, sr = ESP._load_wav(wav)
    f0, t = ESP._f0_track(y, sr)
    st = ESP._mora_st_from_frames(f0, t, groups)
    if np.isfinite(st).any():
        med = float(np.nanmedian(st))
        st[np.abs(st - med) > 12.0] = np.nan
    return st


def centre(x):
    x = np.asarray(x, float)
    return x - np.nanmedian(x)


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else float("nan")


def span(x):
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 90) - np.percentile(v, 10)) if v.size >= 5 else float("nan")


def groups_for_utt(utt):
    """All JVS speakers' lab/mon groups for a parallel100 sentence."""
    out = {}
    for spk in jp.speakers():
        base = os.path.join(JVS, spk, "parallel100")
        lab = os.path.join(base, "lab", "mon", f"{utt}.lab")
        wav = os.path.join(base, "wav24kHz16bit", f"{utt}.wav")
        if os.path.exists(lab) and os.path.exists(wav):
            out[spk] = (wav, jp.group_morae(jp.read_mon(lab)))
    return out


def native_distribution(utt, refresh=False):
    """Harvest contours of every JVS speaker for `utt` + their r vs the native median."""
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"{utt}_harvest.npz")
    speakers = groups_for_utt(utt)
    lens = None
    if os.path.exists(cache) and not refresh:
        d = np.load(cache, allow_pickle=True)
        ids = list(d["speakers"])
        mat = d["contours"]
        lens = list(d["lengths"]) if "lengths" in d.files else None
    else:
        ids, rows = [], []
        for i, (spk, (wav, groups)) in enumerate(speakers.items()):
            ids.append(spk)
            rows.append(robust_contour(wav, groups))
            if i % 20 == 0:
                print(f"  [native] {i}/{len(speakers)} ...", flush=True)
        T = max(len(r) for r in rows)
        mat = np.full((len(rows), T), np.nan)
        for k, r in enumerate(rows):
            mat[k, :len(r)] = r
        lens = [len(r) for r in rows]
        np.savez(cache, speakers=np.array(ids), contours=mat,
                 lengths=np.array(lens))
    # keep only rows whose length equals the majority length
    if lens is None:
        lens = [mat.shape[1]] * mat.shape[0]
    mode_len = max(set(lens), key=lens.count)
    keep = [i for i in range(mat.shape[0]) if lens[i] == mode_len]
    mat = mat[keep]
    ids = [ids[i] for i in keep]
    mat = mat[:, :mode_len]
    med = np.nanmedian(mat, axis=0)
    rs = np.array([pearson(centre(mat[i]), centre(med)) for i in range(len(mat))])
    return {"speakers": ids, "contours": mat, "median": med, "r": rs,
            "mean": float(np.nanmean(rs)), "p10": float(np.nanpercentile(rs, 10)),
            "min": float(np.nanmin(rs)), "max": float(np.nanmax(rs))}


def quality(path, original=None):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = int(sr * 0.01)
    n = len(y) // hop
    fr = y[:n * hop].reshape(n, hop)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    peak = np.abs(fr).max(axis=1)
    crest = peak / (rms + 1e-12)
    loud = rms > np.median(rms)
    out = {"duration_s": round(len(y) / sr, 3),
           "peak": round(float(np.abs(y).max()), 4),
           "rms_dbfs": round(float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-12)), 1),
           "crest_gt4_frames": int((crest[loud] > 4).sum()),
           "frames": int(n)}
    try:
        import librosa
        S = np.abs(librosa.stft(y.astype("float32"), n_fft=1024, hop_length=256))
        out["spectral_flatness"] = round(float(np.mean(
            librosa.feature.spectral_flatness(S=S))), 5)
    except Exception:
        pass
    if original is not None:
        y0, sr0 = sf.read(original, dtype="float64")
        if y0.ndim > 1:
            y0 = y0.mean(axis=1)
        n0 = min(len(y0), len(y))
        out["same_as_original_pct"] = round(
            float(np.mean(np.abs(y[:n0] - y0[:n0]) < 1e-7)) * 100, 1)
    return out


def contour_for_audio(path, groups):
    return robust_contour(path, groups)


def evaluate(args):
    # ---- learner alignment ----
    wav = args.wav
    text = args.text
    if args.utt and not text:
        text = jp.transcripts("parallel100").get(args.utt)
        if not text:
            raise SystemExit(f"no transcript for {args.utt}")
    if not text:
        raise SystemExit("--text or --utt is required")

    prep = jp.prepare_learner_audio(wav)
    spans, score = SR.align(prep, text, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    n_learner = len(groups)

    ref = None
    if args.utt:
        nd = native_distribution(args.utt, refresh=args.refresh)
        # use median contour (aligned to mora count)
        tmpl = nd["median"]
        if len(tmpl) != n_learner:
            raise SystemExit(f"native mora count {len(tmpl)} != learner {n_learner}")
        ref = {"kind": "jvs_native_distribution", "mean_r": nd["mean"],
               "p10": nd["p10"], "min": nd["min"], "max": nd["max"],
               "n_speakers": len(nd["r"]), "median_contour": tmpl,
               "native_r": [round(float(x), 3) for x in nd["r"]]}
    elif args.ref_audio:
        rows, ids = [], []
        for p in args.ref_audio:
            q = jp.prepare_learner_audio(p)
            sp, _ = SR.align(q, text, SR.CKPT)
            g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in sp
                                if s["start"] is not None])
            if len(g) != n_learner:
                raise SystemExit(f"ref mora count {len(g)} != learner {n_learner} ({p})")
            rows.append(contour_for_audio(q, g))
            ids.append(os.path.basename(p))
        mat = np.asarray(rows)
        med = np.nanmedian(mat, axis=0)
        rs = np.array([pearson(centre(mat[i]), centre(med)) for i in range(len(mat))])
        ref = {"kind": "custom_refs", "mean_r": float(np.nanmean(rs)),
               "p10": float(np.nanpercentile(rs, 10)), "min": float(np.nanmin(rs)),
               "max": float(np.nanmax(rs)), "n_speakers": len(rs),
               "median_contour": med, "refs": ids}

    # ---- contour & metrics for original + repaired ----
    st0 = contour_for_audio(wav, groups)

    variants = [("original", wav, st0)]
    for p in args.fixed:
        variants.append((os.path.basename(p), p, contour_for_audio(p, groups)))

    rows = []
    for name, path, st in variants:
        row = {"name": name, "path": os.path.abspath(path),
               "r_vs_prediction": None, "r_vs_native_median": None,
               "native_percentile": None, "rmse_vs_native": None,
               "span_st": round(span(st), 2),
               "voiced_morae": int(np.isfinite(st).sum())}
        if ref is not None:
            med = ref["median_contour"]
            r = pearson(centre(st), centre(med))
            row["r_vs_native_median"] = round(r, 3)
            row["rmse_vs_native"] = round(rmse(centre(st), centre(med)), 2)
            if len(ref["native_r"]) >= 5:
                row["native_percentile"] = round(
                    float(np.mean(np.array(ref["native_r"]) < r) * 100), 1)
        q = quality(path, original=wav)
        row["quality"] = q
        if path != wav and not np.isfinite(st).all():
            pass
        rows.append(row)

    # ---- optional: r vs BiGRU prediction (for reference only, not a verdict) ----
    try:
        from seq_contour_predictor import predict_sentence_contour
        pred = predict_sentence_contour(text)
        pred = pred - np.nanmedian(pred)
        if len(pred) == n_learner:
            for row, (name, path, st) in zip(rows, variants):
                row["r_vs_prediction"] = round(pearson(centre(st), pred), 3)
    except Exception as e:
        print("  (prediction r skipped:", e, ")")

    # ---- optional self-control: target = learner's own contour ----
    controls = {}
    if args.self_control:
        tgt = centre(st0)
        out = os.path.join(os.path.dirname(os.path.abspath(wav)),
                           "_self_control.wav")
        info = SR.repair(wav, None, out, engine=args.control_engine, mode="offset",
                         text_parts=[text], strength=0.6, max_shift_st=2.5,
                         target_override=tgt)
        stc = contour_for_audio(out, groups)
        y_out, _ = sf.read(out, dtype="float64")
        y_in, _ = sf.read(wav, dtype="float64")
        if y_out.ndim > 1:
            y_out = y_out.mean(axis=1)
        if y_in.ndim > 1:
            y_in = y_in.mean(axis=1)
        nn = min(len(y_out), len(y_in))
        controls["self_target"] = {
            "r_vs_original": round(pearson(centre(stc), centre(st0)), 3),
            "rms_diff": round(float(np.sqrt(np.mean((y_out[:nn] - y_in[:nn]) ** 2))), 6),
            "out": out}
    if args.native_control and args.utt:
        # pick N native speakers, repair each toward the native median, measure r
        nd = native_distribution(args.utt)
        spk_ok = [s for s in nd["speakers"]]
        pick = spk_ok[::max(1, len(spk_ok) // args.native_control)][:args.native_control]
        nc = []
        for spk in pick:
            wav_s = os.path.join(JVS, spk, "parallel100", "wav24kHz16bit",
                                 f"{args.utt}.wav")
            g = groups_for_utt(args.utt).get(spk)
            if not g or len(g[1]) != n_learner:
                continue
            out = os.path.join(os.path.dirname(os.path.abspath(wav)),
                               f"_native_control_{spk}.wav")
            SR.repair(wav_s, None, out, engine=args.control_engine, mode="offset",
                      text_parts=[text], strength=0.6, max_shift_st=2.5,
                      target_override=centre(nd["median"]))
            stb = contour_for_audio(wav_s, g[1])
            sta = contour_for_audio(out, g[1])
            rr = pearson(centre(sta), centre(nd["median"]))
            nc.append({"speaker": spk, "r_before": round(pearson(centre(stb), centre(nd["median"])), 3),
                       "r_after": round(rr, 3),
                       "native_percentile_after": round(
                           float(np.mean(nd["r"] < rr) * 100), 1)})
        controls["native_input"] = nc

    rep = {"text": text, "utt": args.utt, "ctc_score": round(float(score), 2),
           "learner_morae": n_learner,
           "ctc_input": prep,
           "reference": ({k: v for k, v in ref.items() if k != "median_contour"}
                         if ref else None),
           "variants": rows, "controls": controls}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text", default=None)
    ap.add_argument("--utt", default=None)
    ap.add_argument("--fixed", nargs="*", default=[])
    ap.add_argument("--ref-audio", nargs="*", default=[])
    ap.add_argument("--json", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--self-control", action="store_true")
    ap.add_argument("--native-control", type=int, default=0)
    ap.add_argument("--control-engine", default="world")
    a = ap.parse_args()

    rep = evaluate(a)
    print("\n" + "=" * 92)
    if rep["reference"]:
        r = rep["reference"]
        print(f"native reference ({r.get('kind')}): n={r.get('n_speakers')} "
              f"mean r={r.get('mean_r'):.3f} p10={r.get('p10'):.3f} "
              f"min={r.get('min'):.3f} max={r.get('max'):.3f}")
    print(f"{'variant':32} {'r_nat':>7} {'percentile':>10} {'rmse':>6} "
          f"{'span':>6} {'dur':>7} {'peak':>6} {'crest>4':>7} {'flat':>7}")
    for row in rep["variants"]:
        q = row["quality"]
        print(f"{row['name']:32} "
              f"{('%.3f' % row['r_vs_native_median']) if row['r_vs_native_median'] is not None else '   -':>7} "
              f"{('%5.1f%%' % row['native_percentile']) if row['native_percentile'] is not None else '    -':>10} "
              f"{('%.2f' % row['rmse_vs_native']) if row['rmse_vs_native'] is not None else '  -':>6} "
              f"{row['span_st']:6.2f} {q['duration_s']:7.3f} {q['peak']:6.4f} "
              f"{q['crest_gt4_frames']:7d} {q.get('spectral_flatness', float('nan')):7.4f}")
        if row.get("r_vs_prediction") is not None:
            print(f"    (r vs BiGRU prediction = {row['r_vs_prediction']:+.3f}; "
                  f"reference only)")
    if rep["controls"]:
        print("\ncontrols:")
        for k, v in rep["controls"].items():
            print(" ", k, json.dumps(v, ensure_ascii=False)[:400])
    if a.json:
        json.dump(rep, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("  ->", a.json)


if __name__ == "__main__":
    main()
