#!/usr/bin/env python3
"""Speaker acoustic profile: timbre lock / safety gate + 100-JVS-voice style retrieval.

Two SEPARATE profiles are extracted per speaker:

  timbre_profile  -- what the voice IS (absolute pitch, formants, noise). Used to keep the
                     learner's own timber and to set the individual legal pitch range
                     [-10 st, +12 st] around his own f0 median.
  prosody_vector  -- HOW the speaker moves (10 dynamic features, standardised). Used to
                     retrieve the closest JVS narrators for style matching. It deliberately
                     contains NO absolute f0, so two speakers with very different voices can
                     still be matched on rhythm and intonation habits.

Standalone: no existing diagnostic/repair script is modified or imported for its production
behaviour; only the read-only helpers (jvs_prosody, align_phones) are used.

Modes
-----
build-jvs --out dataset/jvs100_style_vectors.npz
    jvs001..jvs100, first 20 parallel100 sentences each, averaged per speaker. Uses the
    shipped `lab/mon` alignments (exact phone boundaries, no CTC needed).
match --wav learner.wav --text "..." --db dataset/jvs100_style_vectors.npz --out p.json
    CTC-aligns the learner, extracts both profiles, standardises with the JVS scaler, and
    reports the Top-3 JVS narrators by cosine similarity plus a per-item comparison on
    speech rate / pitch span / pause habits.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

VOWELS = {"a", "i", "u", "e", "o", "I", "U"}
PAUSE = {"sil", "pau", "sp"}
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
N_JVS_UTTS = 20
F0_FLOOR = 65.0
F0_CEIL = 500.0

FEATURE_NAMES = [
    "articulation_rate_mora_per_sec",
    "pitch_span_p90_p10_st",
    "initial_rise_st",
    "pause_freq_per_10_mora",
    "mean_pause_duration_ms",
    "pitch_reset_after_pause_st",
    "downstep_slope_st",
    "declination_rate_st_per_sec",
    "vowel_duration_ratio",
    "special_mora_ratio",
]
TIMBRE_KEYS = [
    "f0_med_hz", "f0_p05_hz", "f0_p95_hz", "legal_lo_hz", "legal_hi_hz",
    "mean_f1_hz", "mean_f2_hz", "mean_f3_hz", "hnr_db", "noise_floor_rms",
]
# shown in the Top-3 comparison table: speech rate / pitch span / pause habits
COMPARE_KEYS = [
    "articulation_rate_mora_per_sec",
    "pitch_span_p90_p10_st",
    "pause_freq_per_10_mora",
    "mean_pause_duration_ms",
]


# --------------------------------------------------------------------------- helpers
def _load_wav(path):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def _f0_track(y, sr):
    f0, t = pw.harvest(y, sr, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL, frame_period=5.0)
    return f0, t


def _mora_st_from_frames(f0, t, groups):
    """Per-mora median F0 in semitones re 100 Hz, from the harvest frame track."""
    out = []
    for g in groups:
        a, b = g[0][0], g[-1][1]
        m = (t >= a) & (t <= b) & (f0 > 0)
        out.append(12.0 * np.log2(float(np.median(f0[m])) / 100.0) if m.sum() >= 2 else np.nan)
    return np.array(out)


def _special_mora_flags(groups):
    """Classify each mora as 促音 cl / 撥音 N / 長音 (repeated vowel) or None."""
    flags = []
    for i, g in enumerate(groups):
        phones = [p for (_, _, p) in g]
        if len(phones) == 1 and phones[0] == "cl":
            flags.append("sokuon")
        elif len(phones) == 1 and phones[0] == "N":
            flags.append("hatsuon")
        elif (len(phones) == 1 and phones[0] in VOWELS and i > 0
              and groups[i - 1][-1][2] == phones[0]):
            flags.append("chouon")
        else:
            flags.append(None)
    return flags


# --------------------------------------------------------------------------- profiles
def timbre_profile(y, sr, spans, f0=None):
    if f0 is None:
        f0, _t = _f0_track(y, sr)
    v = f0[f0 > 0]
    if v.size < 5:
        raise ValueError("no voiced frames")
    med = float(np.median(v))
    prof = {
        "f0_med_hz": med,
        "f0_p05_hz": float(np.percentile(v, 5)),
        "f0_p95_hz": float(np.percentile(v, 95)),
        "legal_lo_hz": med * 2.0 ** (-10.0 / 12.0),
        "legal_hi_hz": med * 2.0 ** (12.0 / 12.0),
    }

    import parselmouth
    snd = parselmouth.Sound(np.asarray(y, dtype="float64"), sampling_frequency=sr)
    max_formant = 5500 if med > 165.0 else 5000
    fm = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=max_formant,
                             time_step=0.01)
    f1s, f2s, f3s = [], [], []
    for (a, b, ph) in spans:
        if ph not in VOWELS:
            continue
        tt = np.arange(a + 0.005, b - 0.005, 0.01)
        for x in tt:
            if x <= 0 or x >= len(y) / sr:
                continue
            f1 = fm.get_value_at_time(1, x)
            f2 = fm.get_value_at_time(2, x)
            f3 = fm.get_value_at_time(3, x)
            if f1 and f2 and f3 and np.isfinite(f1) and np.isfinite(f2) and np.isfinite(f3):
                f1s.append(f1)
                f2s.append(f2)
                f3s.append(f3)
    prof["mean_f1_hz"] = float(np.mean(f1s)) if f1s else float("nan")
    prof["mean_f2_hz"] = float(np.mean(f2s)) if f2s else float("nan")
    prof["mean_f3_hz"] = float(np.mean(f3s)) if f3s else float("nan")

    hn = snd.to_harmonicity(time_step=0.01)
    hv = np.asarray(hn.values[0], dtype="float64")
    hv = hv[hv > -50.0]
    prof["hnr_db"] = float(np.mean(hv)) if hv.size else float("nan")

    hop = max(1, int(round(sr * 0.02)))
    n = len(y) // hop
    if n > 0:
        fr = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
        k = max(1, int(round(0.15 * n)))
        prof["noise_floor_rms"] = float(np.mean(np.sort(fr)[:k]))
    else:
        prof["noise_floor_rms"] = float("nan")
    return prof


def prosody_vector(y, sr, spans, groups, f0=None, t=None):
    """The 10 style features. No absolute f0 anywhere -- only relative shapes."""
    if f0 is None or t is None:
        f0, t = _f0_track(y, sr)
    st_full = np.full(f0.shape, np.nan)
    st_full[f0 > 0] = 12.0 * np.log2(f0[f0 > 0] / 100.0)
    mora_st = _mora_st_from_frames(f0, t, groups)
    n_mora = len(groups)
    mora_start = np.array([g[0][0] for g in groups])
    mora_end = np.array([g[-1][1] for g in groups])
    mora_dur = np.maximum(mora_end - mora_start, 1e-6)
    net_time = float(mora_dur.sum())

    out = {}
    out["articulation_rate_mora_per_sec"] = (
        n_mora / net_time if net_time > 0 else 0.0)

    sv = st_full[np.isfinite(st_full)]
    out["pitch_span_p90_p10_st"] = (
        float(np.percentile(sv, 90) - np.percentile(sv, 10)) if sv.size >= 5 else 0.0)

    ok = np.isfinite(mora_st)
    first2 = mora_st[:2][np.isfinite(mora_st[:2])]
    med_all = float(np.nanmedian(mora_st)) if ok.any() else float("nan")
    out["initial_rise_st"] = (float(np.mean(first2) - med_all)
                              if first2.size and np.isfinite(med_all) else 0.0)

    gaps = mora_start[1:] - mora_end[:-1]
    pause_idx = np.where(gaps > 0.08)[0]
    out["pause_freq_per_10_mora"] = float(len(pause_idx) / max(n_mora, 1) * 10.0)
    out["mean_pause_duration_ms"] = (
        float(np.mean(gaps[pause_idx]) * 1000.0) if len(pause_idx) else 0.0)

    resets = []
    for i in pause_idx:
        a, b = mora_end[i], mora_start[i + 1]
        pre = st_full[(t >= mora_start[i]) & (t <= a)]
        post = st_full[(t >= b) & (t <= mora_end[i + 1])]
        pre = pre[np.isfinite(pre)]
        post = post[np.isfinite(post)]
        if pre.size and post.size:
            resets.append(float(np.median(post) - np.median(pre)))
    out["pitch_reset_after_pause_st"] = float(np.mean(resets)) if resets else 0.0

    # drops between adjacent morae (the accent nucleus is where these are largest)
    drops = []
    for i in range(1, n_mora):
        a, b = mora_st[i - 1], mora_st[i]
        if np.isfinite(a) and np.isfinite(b) and (b - a) <= -1.5:
            drops.append(float(b - a))
    out["downstep_slope_st"] = float(np.mean(drops)) if drops else 0.0

    tf = t[np.isfinite(st_full)]
    sf_ = st_full[np.isfinite(st_full)]
    if tf.size >= 5:
        slope = float(np.polyfit(tf, sf_, 1)[0])
    else:
        slope = 0.0
    out["declination_rate_st_per_sec"] = slope

    vowel_dur = sum(b - a for (a, b, ph) in spans if ph in VOWELS)
    out["vowel_duration_ratio"] = float(vowel_dur / net_time) if net_time > 0 else 0.0

    flags = _special_mora_flags(groups)
    mean_dur = float(np.mean(mora_dur)) if n_mora else 0.0
    ratios = [float(mora_dur[i]) / mean_dur for i, f in enumerate(flags)
              if f is not None and mean_dur > 0]
    out["special_mora_ratio"] = float(np.mean(ratios)) if ratios else 0.0

    vec = np.array([out[k] for k in FEATURE_NAMES], dtype="float64")
    return out, vec


def analyse(y, sr, spans):
    groups = jp.group_morae(spans)
    if not groups:
        raise ValueError("no morae after grouping")
    f0, t = _f0_track(y, sr)          # computed ONCE, shared by both profiles
    tp = timbre_profile(y, sr, spans, f0=f0)
    pv, vec = prosody_vector(y, sr, spans, groups, f0=f0, t=t)
    return tp, pv, vec, len(groups)


# --------------------------------------------------------------------------- build JVS
def _extract_one_speaker(args):
    """Worker: extract the averaged profiles for one JVS speaker. Module-level for pool use.

    A speaker is DROPPED, not patched, when his data is not usable: jvs006 and jvs028 ship
    no lab/mon and no lab/ful at all, so their phone boundaries would have to be invented by
    CTC. A style library must not contain profiles measured by a different tool than everyone
    else's; those two speakers are excluded and reported instead.
    """
    spk, utts = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    base = os.path.join(jp.JVS, spk, "parallel100")
    tps, vecs, n_used = [], [], 0
    missing_label = 0
    for u in utts:
        wav = os.path.join(base, "wav24kHz16bit", f"{u}.wav")
        lab = os.path.join(base, "lab", "mon", f"{u}.lab")
        if not os.path.exists(wav):
            continue
        if not os.path.exists(lab):
            missing_label += 1
            continue
        try:
            y, sr = _load_wav(wav)
            spans = jp.read_mon(lab)
            tp, _pv, vec, _n = analyse(y, sr, spans)
            tps.append(tp)
            vecs.append(vec)
            n_used += 1
        except Exception as e:  # noqa: BLE001
            print(f"    {spk}/{u}: {type(e).__name__}: {e}", flush=True)
    if missing_label and not tps:
        return ("drop", spk, f"missing lab/mon for {missing_label} utterances",
                None, None)
    if not tps:
        return ("drop", spk, "no usable utterances", None, None)
    tp_mean = {k: float(np.mean([t[k] for t in tps])) for k in TIMBRE_KEYS}
    return ("ok", spk, f"{n_used} utterances", tp_mean,
            np.mean(np.array(vecs), axis=0))


def build_jvs(out_path):
    from concurrent.futures import ProcessPoolExecutor

    speakers = jp.speakers()[:100]
    transcripts = jp.transcripts("parallel100")
    utts = sorted(transcripts)[:N_JVS_UTTS]
    workers = int(os.environ.get("PROFILE_WORKERS", max(1, min(10, os.cpu_count() or 1))))
    print(f"speakers {len(speakers)}  utterances per speaker {len(utts)}  workers {workers}",
          flush=True)

    timbres, raws, ids, dropped = [], [], [], []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_one_speaker, [(s, utts) for s in speakers]):
            done += 1
            status = res[0]
            if status == "drop":
                dropped.append({"speaker": res[1], "reason": res[2]})
                print(f"  DROP {res[1]}: {res[2]}", flush=True)
                continue
            spk, note, tp_mean, vec_mean = res[1], res[2], res[3], res[4]
            timbres.append(tp_mean)
            raws.append(vec_mean)
            ids.append(spk)
            if done % 10 == 0:
                print(f"  {done}/{len(speakers)} done (last {spk}: "
                      f"f0 {tp_mean['f0_med_hz']:.0f} Hz)", flush=True)

    raw = np.array(raws, dtype="float64")
    tmat = {k: np.array([t[k] for t in timbres], dtype="float64") for k in TIMBRE_KEYS}
    if raw.size == 0:
        raise SystemExit("no speaker data extracted")
    if not np.all(np.isfinite(raw)) or any(not np.all(np.isfinite(v)) for v in tmat.values()):
        bad = [ids[i] for i in range(len(ids))
               if not np.all(np.isfinite(raw[i])) or
               any(not np.isfinite(tmat[k][i]) for k in TIMBRE_KEYS)]
        raise SystemExit(f"NaN/Inf in extracted profiles: {bad[:10]}")

    # Robust outlier filter. A speaker whose feature sits >5 MAD from the group median on any
    # dimension would dominate that dimension after standardisation (jvs071 had a mean pause
    # of 1411 ms against a 468 ms median: 11.5 MAD, and alone squashed the whole z-axis).
    # A clean library matters more than one unusual style, so such speakers are dropped and
    # reported rather than kept.
    med = np.median(raw, axis=0)
    mad = np.median(np.abs(raw - med), axis=0)
    keep_mask = np.ones(len(ids), dtype=bool)
    for i in range(len(ids)):
        for j, nm in enumerate(FEATURE_NAMES):
            if mad[j] > 1e-12 and abs(raw[i, j] - med[j]) > 5.0 * mad[j]:
                keep_mask[i] = False
                dropped.append({"speaker": ids[i],
                                "reason": f"outlier {nm}: {raw[i, j]:.3f} vs med {med[j]:.3f}"})
                print(f"  DROP {ids[i]}: outlier on {nm} "
                      f"({raw[i, j]:.3f} vs median {med[j]:.3f})", flush=True)
                break
    if not keep_mask.all():
        ids = [s for s, k in zip(ids, keep_mask) if k]
        raw = raw[keep_mask]
        tmat = {k: v[keep_mask] for k, v in tmat.items()}
        print(f"  after outlier filter: {len(ids)} speakers kept", flush=True)

    mu = raw.mean(axis=0)
    sd = raw.std(axis=0)
    sd_safe = np.where(sd > 1e-9, sd, 1.0)
    z = (raw - mu) / sd_safe
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    vecs = z / norms

    np.savez(out_path,
             speaker_ids=np.array(ids),
             feature_names=np.array(FEATURE_NAMES),
             timbre_keys=np.array(TIMBRE_KEYS),
             **{f"timbre_{k}": v for k, v in tmat.items()},
             prosody_features=raw,
             scaler_mean=mu,
             scaler_std=sd_safe,
             prosody_vectors=vecs,
             dropped_speakers=np.array([d["speaker"] for d in dropped]),
             dropped_reasons=np.array([d["reason"] for d in dropped]))
    print(f"\n  speakers kept: {len(ids)}  dropped: {len(dropped)}")
    for d in dropped:
        print(f"    DROPPED {d['speaker']}: {d['reason']}")
    print(f"  prosody_features {raw.shape}  scaler_mean {np.round(mu, 3)}")
    print(f"  -> {out_path}")


# --------------------------------------------------------------------------- match
def _standardise(vec, mu, sd):
    z = (vec - mu) / np.where(sd > 1e-9, sd, 1.0)
    n = float(np.linalg.norm(z))
    return z / n if n > 1e-9 else z


def match(wav, text, db_path, out_path):
    from align_phones import align

    db = np.load(db_path, allow_pickle=True)
    ids = list(db["speaker_ids"])
    X = db["prosody_vectors"]
    mu = db["scaler_mean"]
    sd = db["scaler_std"]

    prep = jp.prepare_learner_audio(wav)
    print(f"  输入已归一 -> {prep}")
    spans_dict, score = align(prep, text, CKPT)
    spans = [(s["start"], s["end"], s["phone"]) for s in spans_dict
             if s["start"] is not None]
    print(f"  CTC score {score:.2f}, phone spans {len(spans)}")

    y, sr = _load_wav(prep)
    tp, pv, vec, n_mora = analyse(y, sr, spans)
    z = _standardise(vec, mu, sd)
    sims = X @ z
    order = np.argsort(-sims)
    top3 = [(ids[i], float(sims[i])) for i in order[:3]]

    report = {
        "input": {"wav": os.path.abspath(wav), "text": text, "ctc_score": score,
                  "morae": n_mora},
        "timbre_profile": tp,
        "prosody_vector": [round(float(v), 4) for v in z],
        "prosody_raw": pv,
        "top3": [{"speaker": s, "cosine": round(c, 4)} for s, c in top3],
    }

    print("\n=== 学习者音色 / 安全门控 ===")
    print(f"  f0 中位 {tp['f0_med_hz']:.1f} Hz  (p05 {tp['f0_p05_hz']:.1f}, "
          f"p95 {tp['f0_p95_hz']:.1f})")
    print(f"  合法相对音域 [-10,+12] st -> {tp['legal_lo_hz']:.1f} .. {tp['legal_hi_hz']:.1f} Hz")
    print(f"  F1/F2/F3 {tp['mean_f1_hz']:.0f} / {tp['mean_f2_hz']:.0f} / "
          f"{tp['mean_f3_hz']:.0f} Hz   HNR {tp['hnr_db']:.1f} dB   "
          f"噪声底 {tp['noise_floor_rms']:.6f}")

    print("\n=== Top-3 风格匹配 ===")
    print(f"  {'rank':>4} {'speaker':8} {'cosine':>7}")
    for i, (s, c) in enumerate(top3, 1):
        print(f"  {i:4d} {s:8} {c:+7.3f}")

    print("\n=== 逐项对比（语速 / 音域跨度 / 停顿习惯）===")
    print(f"  {'feature':30} {'learner':>10} " +
          " ".join(f"{s:>10}" for s, _ in top3))
    print("\n  学习者语速 {:.2f} 拍/秒，音域跨度 {:.2f} st，每10拍停顿 {:.2f} 次（平均 {:.0f} ms）"
          .format(pv["articulation_rate_mora_per_sec"],
                  pv["pitch_span_p90_p10_st"],
                  pv["pause_freq_per_10_mora"],
                  pv["mean_pause_duration_ms"]))
    for k in FEATURE_NAMES:
        row = f"  {k:30} {pv[k]:10.3f} "
        for s, _ in top3:
            idx = ids.index(s)
            row += f" {db['prosody_features'][idx][FEATURE_NAMES.index(k)]:10.3f}"
        print(row)

    report["comparison"] = {
        "learner": {k: pv[k] for k in FEATURE_NAMES},
        "top3": {s: {k: float(db["prosody_features"][ids.index(s)][FEATURE_NAMES.index(k)])
                     for k in FEATURE_NAMES} for s, _ in top3},
        "feature_names": FEATURE_NAMES,
    }
    json.dump(report, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n  -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-jvs")
    b.add_argument("--out", default=os.path.join(AC, "dataset", "jvs100_style_vectors.npz"))
    m = sub.add_parser("match")
    m.add_argument("--wav", required=True)
    m.add_argument("--text", required=True)
    m.add_argument("--db", default=os.path.join(AC, "dataset", "jvs100_style_vectors.npz"))
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "build-jvs":
        build_jvs(a.out)
    else:
        match(a.wav, a.text, a.db, a.out)


if __name__ == "__main__":
    main()
