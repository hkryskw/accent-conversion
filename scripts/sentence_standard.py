#!/usr/bin/env python3
"""Sentence-level pitch standard built from JVS parallel, plus a checker.

The standard is measured, not trained: for each shared sentence, every speaker's per-mora
F0 contour (from JVS's own alignments) is offset-normalised and the median across ~100
professional speakers becomes the target. A learner is judged by the Pearson correlation
between their contour and that target.

Why correlation and not "distance from the mean": per-mora absolute pitch differs between
natives with SD 1.70 semitones, so a distance rule would fail ~52% of native morae.
Contour SHAPE is consistent (mean r 0.91), and it is what separates the two realistic
learner errors -- no downstep at all (flattened), and downstep one mora early.

Threshold provenance (scripts/calibrate_sentence_standard.py, 10 sentences x 98 speakers,
80/20 speaker split): threshold = build p10 = 0.870 -> HELD-OUT native pass rate 92.5%.
Corrupting a native contour by shifting the downstep 2 morae earlier drops r to 0.76-0.85
(flagged); flattening it drops r below 0. So the rule is neither vacuous nor unfair.

Usage
    python sentence_standard.py build [--from-cache /tmp/jvs_contours_10.npz]
    python sentence_standard.py check --utt VOICEACTRESS100_001 --jvs-spk jvs098
    python sentence_standard.py check --utt VOICEACTRESS100_003 --wav my_take.wav
    python sentence_standard.py selftest
"""
import argparse
import json
import os
import sys

import numpy as np

AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

DB_NPZ = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
DB_JSON = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
# The 100-sentence DB stores a calibrated threshold table rather than one number.
DEFAULT_THRESHOLD = 0.870
# Threshold for the BiGRU sequence standard. Derived, not guessed: on 20 sentences the model
# never saw, the contour correlation has p10 = 0.823, so demanding 0.820 keeps native
# fairness at >= 90% by construction. Do not raise it without re-measuring that p10.
SEQ_THRESHOLD = 0.820
SHORT_WORD_MAX_MORAE = 4
# Tier 1 exists because a sentence-level model is the wrong instrument for an isolated short
# word: measured on minimal pairs it gave 箸 a 0.06 st fall (i.e. flat) and reversed 雨.
# The dictionary accent is exact there, so short single words are routed to it instead.
DOWN_ST = 4.0             # a >=4 st adjacent fall is a downstep event
DEFAULT_THRESHOLD = 0.870  # build p10 from the calibration experiment
MIN_SPEAKERS = 20


def build(from_cache=None, utts=None, out_npz=DB_NPZ, out_json=DB_JSON):
    """Collect per-mora contours for shared sentences and store the median template."""
    if from_cache and os.path.exists(from_cache):
        d = np.load(from_cache, allow_pickle=True)
        raw = {tuple(k.split("|")): v for k, v in d.items()}
        print(f"loaded {len(raw)} contours from cache {from_cache}")
    else:
        tr = jp.transcripts()
        want = sorted(tr)[: (utts or 10)]
        spks = jp.speakers()
        raw = {}
        for u in want:
            for s in spks:
                v = jp.contour_from_jvs(s, u)
                if v is not None:
                    raw[(u, s)] = v
            print(f"  {u}: {sum(1 for k in raw if k[0] == u)} speakers", flush=True)

    by_utt = {}
    for (u, s), v in raw.items():
        by_utt.setdefault(u, {})[s] = v

    tmpl, meta = {}, {}
    for u, per in by_utt.items():
        counts = [len(v) for v in per.values()]
        modal = max(set(counts), key=counts.count)
        per = {s: v for s, v in per.items() if len(v) == modal}
        if len(per) < MIN_SPEAKERS:
            print(f"  skip {u}: only {len(per)} usable speakers")
            continue
        norm = np.array([v - np.nanmean(v) for v in per.values()])
        med = np.nanmedian(norm, axis=0)
        sd = np.nanstd(norm, axis=0)
        votes = np.zeros(modal)
        for v in norm:
            dd = np.diff(v)
            for k, val in enumerate(dd):
                if val <= -DOWN_ST:
                    votes[k + 1] += 1
        cons = votes >= 0.5 * len(norm)
        tmpl[u] = med
        meta[u] = {"morae": modal, "n_speakers": len(per),
                   "downsteps": [int(i) for i in np.where(cons)[0]],
                   "mean_sd_st": float(np.nanmean(sd))}

    np.savez_compressed(out_npz, **tmpl)
    json.dump({"threshold": DEFAULT_THRESHOLD, "down_st": DOWN_ST,
               "sentences": meta}, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\nwrote {len(tmpl)} templates -> {out_npz}")
    print(f"meta -> {out_json}")
    return tmpl, meta


def load_db(gender=None):
    """Load the template DB. `gender` in {"male","female",None} -> gender-matched or mixed.

    Gender-matched templates exist because female narrators are measurably more consistent
    (per-mora SD 2.14 st vs 3.06 st for males). The gain is however small and measured, not
    assumed: held-out native mean r is 0.9273 (female) and 0.9244 (male) against the mixed
    0.930, and the 90%-pass threshold comes out at 0.870 for both. The reason is that male
    and female median contours correlate 0.9756 -- the shape is shared, and mean-centring
    already removes the absolute pitch difference that separates the voices.
    """
    if gender in ("male", "female"):
        npz = os.path.join(AC, "dataset", f"jvs_sentence_std_100_{gender}.npz")
        js = os.path.join(AC, "dataset", f"jvs_sentence_std_100_{gender}.json")
        if os.path.exists(npz) and os.path.exists(js):
            tmpl = dict(np.load(npz, allow_pickle=True))
            meta = json.load(open(js, encoding="utf-8"))
            meta.setdefault("threshold", meta.get("thresholds", {}).get("pass_90",
                                                                         DEFAULT_THRESHOLD))
            return tmpl, meta
    if not os.path.exists(DB_NPZ):
        raise SystemExit(f"no template DB; run: python {sys.argv[0]} build")
    d = np.load(DB_NPZ, allow_pickle=True)
    tmpl = {k: d[k] for k in d.files}
    meta = json.load(open(DB_JSON, encoding="utf-8"))
    return tmpl, meta


VOICE_FEMALE_HZ = 165.0   # median F0 above this is treated as a female voice


def detect_gender(wav_path):
    """Rough male/female split from the median F0 of the take.

    Deliberately crude and only used to pick a template: 165 Hz sits between adult Japanese
    male (~110-140 Hz) and female (~200-250 Hz) medians. Returns None when no pitch is found.
    """
    try:
        import numpy as _np
        import parselmouth
        import soundfile as _sf
        y, sr = _sf.read(wav_path, dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        snd = parselmouth.Sound(y, sampling_frequency=sr)
        p = snd.to_pitch(pitch_floor=70, pitch_ceiling=500, time_step=0.01)
        arr = p.selected_array["frequency"]
        pos = arr[arr > 0]
        if pos.size < 5:
            return None
        med = float(_np.median(pos))
        return "female" if med > VOICE_FEMALE_HZ else "male"
    except Exception:
        return None


# ---------------------------------------------------------------- three-tier routing
def is_short_word(text):
    """True for a single CONTENT word of at most SHORT_WORD_MAX_MORAE morae.

    accent_nucleus.words() also lists particles (を, が), so counting its records would send
    はしを / こころが down the sentence path even though they are one word plus a particle.
    Content words are therefore counted by POS here, and the mora total comes from
    split_morae (mora_size disagrees with the reading for words like コンピュータ).
    """
    try:
        import pyopenjtalk
        from phase2_mora import split_morae
        nodes = [n for n in pyopenjtalk.run_frontend(text)
                 if n.get("pos") not in ("記号", "特殊")]
        content = [n for n in nodes if n.get("pos") not in ("助詞", "助動詞")]
        if len(content) != 1:
            return False
        total = 0
        for n in nodes:
            pron = "".join(ch for ch in (n.get("pron") or n.get("read") or "")
                           if 0x3040 <= ord(ch) <= 0x30FF or ch == "ー")
            total += len(split_morae(pron))
        return total <= SHORT_WORD_MAX_MORAE
    except Exception:
        return False


def resolve_reference(utt=None, text=None, tmpl=None, meta=None):
    """Pick the standard to judge against. Returns a dict, or None when nothing applies.

    Tier 1 (short single word) is checked before tier 2 so isolated words go to the
    dictionary; tier 2 (native median template) is checked before the sequence model so the
    100 JVS sentences keep exactly the behaviour their thresholds were calibrated on.
    """
    if tmpl is None or meta is None:
        tmpl, meta = load_db()
    if text and is_short_word(text):
        return {"kind": "word", "text": text}
    if utt and utt in tmpl:
        e = meta["sentences"].get(utt, {})
        return {"kind": "native", "text": text or jp.transcripts().get(utt),
                "contour": tmpl[utt], "cons": e.get("downsteps") or [],
                "threshold": meta.get("threshold", DEFAULT_THRESHOLD),
                "bounds": e.get("downstep_bounds"),
                "pbounds": e.get("downstep_pos_bounds"),
                "entry": e,
                "source": f"母语中位模板（{e.get('n_speakers', '?')} 位播音员）"}
    if not text:
        return None
    from seq_contour_predictor import contour_downsteps, predict_sentence_contour
    c = predict_sentence_contour(text)
    return {"kind": "seq", "text": text, "contour": c,
            "cons": contour_downsteps(c), "threshold": SEQ_THRESHOLD,
            "bounds": None, "pbounds": None,
            "entry": {"morae": int(len(c))},
            "source": f"BiGRU 序列预测 (阈值 {SEQ_THRESHOLD:.3f})"}


def _downsteps(v):
    dd = np.diff(v)
    return [k + 1 for k, val in enumerate(dd) if val <= -DOWN_ST]


MLENV = "/root/mlenv/bin/python"


def _asr_text(wav):
    """Whisper hypothesis for a take, used only as a wrong-sentence guard."""
    import subprocess
    out = os.path.join(AC, "test_inbox", "out", "_work", "_asr_guard.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    subprocess.run([MLENV, os.path.join(AC, "scripts", "asr_words_cli.py"), out, wav],
                   capture_output=True, text=True)
    if not os.path.exists(out):
        return None
    try:
        d = json.load(open(out, encoding="utf-8"))
    except Exception:
        return None
    return list(d.values())[0]["text"] if d else None


def _norm_text(s):
    """Strip punctuation and unify kana width so ASR and target are comparable."""
    import unicodedata
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch for ch in s if ch not in "、。，．！？!?.,「」『』 　\n\t")


def _reading_of(text):
    """Kana reading of `text`, so kanji input can be compared against kana ASR output.

    Comparing surface forms rejected correct takes: with target 橋 and ASR はし the guard
    reported "recording does not match the target" and refused to judge. G2P both sides.
    """
    if not text:
        return ""
    try:
        import pyopenjtalk
        r = pyopenjtalk.g2p(text, kana=True)
        if r:
            return _norm_text(r)
    except Exception:
        pass
    return _norm_text(text)


def text_matches(target, heard, threshold=0.40):
    """Is `heard` plausibly the same sentence as `target`?

    Needed because forced alignment silently succeeds on the WRONG sentence: it forces the
    target phone sequence onto any audio, so the mora count always comes out right (an
    already documented trap) and the verdict is confident nonsense. Real case: takes of
    sentence 006 were scored against 003's template; alignment reported 40/40 morae and
    returned r = -0.05 with garbage downsteps. Comparing an ASR hypothesis catches it.
    """
    import difflib
    a, b = _reading_of(target), _reading_of(heard)
    if not a or not b:
        return None
    a = a[:120]
    b = b[:120]
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


GATE_MAD_K = 3.0
GATE_FLOOR_ST = 12.0      # a natural declarative sentence rarely spans beyond +-12 st
GATE_LO_ST = -12.0        # physical range guard, relative to the speaker's own median
GATE_HI_ST = 15.0
OUTLIER_FRAC_LIMIT = 0.20  # more than 20% gated => band-limited input, do not judge


def gate_contour(st, mad_k=GATE_MAD_K, floor_st=GATE_FLOOR_ST,
                 lo_st=GATE_LO_ST, hi_st=GATE_HI_ST):
    """Mark implausible morae as NaN (treated exactly like an unvoiced mora).

    TWO independent protections, because each alone has a failure mode:

    * relative gate  |v - median| > max(k*MAD, floor)
      MAD adapts to how wiggly the contour is, but on a very flat sentence MAD is tiny and
      would delete genuine accent peaks -- hence the 12 st floor.
    * physical range  median + lo_st .. median + hi_st
      A hard guard against harmonic locking, where a single mora lands at 2-4x the
      fundamental (measured: mora 37 jumped from +5.4 st to +27.7 st under a 180 Hz
      high-pass, and that ONE value dropped the sentence correlation 0.95 -> 0.63).

    Returns (gated_contour, n_outliers).
    """
    out = np.array(st, dtype=float, copy=True)
    fin = np.isfinite(out)
    if fin.sum() < 3:
        return out, int((~fin).sum())
    med = float(np.median(out[fin]))
    mad = float(np.median(np.abs(out[fin] - med))) * 1.4826
    tol = max(mad_k * mad, floor_st)
    bad = fin & (np.abs(out - med) > tol)
    bad = bad | (fin & ((out - med) < lo_st))
    bad = bad | (fin & ((out - med) > hi_st))
    n_out = int(np.sum(bad))
    out[bad] = np.nan
    return out, n_out


def _fill_isolated_nan(a):
    """Interpolate ONLY single-NaN gaps; leave longer gaps untouched.

    Needed before differencing: if mora k is gated, np.diff turns the k-1 and k deltas
    into NaN as well. If the neighbour happens to be a consensus downstep, that downstep
    disappears from the delta series and the misplacement goes undetected -- a leak that
    only appears when gating is enabled.
    """
    out = np.array(a, dtype=float, copy=True)
    n = len(out)
    i = 0
    while i < n:
        if np.isnan(out[i]):
            j = i
            while j < n and np.isnan(out[j]):
                j += 1
            if (j - i) == 1 and i > 0 and j < n:
                out[i] = 0.5 * (out[i - 1] + out[j])
            i = j
        else:
            i += 1
    return out


def delta_corr(a, b):
    """Correlation of the first difference series (dF0 per mora)."""
    fa, fb = _fill_isolated_nan(a), _fill_isolated_nan(b)
    da, db = np.diff(fa), np.diff(fb)
    ok = np.isfinite(da) & np.isfinite(db)
    if ok.sum() < 4:
        return float("nan")
    return float(np.corrcoef(da[ok], db[ok])[0, 1])


POS_BASE_TOL = 1.2     # physical floor of the centroid tolerance, in morae
FLAT_DROP_ST = -1.5    # a consensus downstep shallower than this means "no drop at all"

# FINAL DESIGN DECISION (2026-12-14), do not re-enable local gating without new evidence:
#
#   verdict  = global contour correlation r >= threshold
#   diagnosis = per-downstep amplitude + centroid offset (reported, never gating)
#
# Reason, measured on 1998 held-out natives with 1998 corrupted variants each:
#   adding the local amplitude test as a GATE costs 7.6 points of native fairness
#   (91.1% -> 83.5%) and buys only 5.7 / 8.1 points on shift1/shift2; adding the centroid
#   position test costs another 5.0 points for +3.2 / +2.6. Meanwhile flatten ("no downstep
#   at all"), which is the error class learners actually make, is ALREADY caught by r at
#   98.2%. So the local tests add almost nothing as a gate and hurt fairness.
#
# What the local tests ARE good for: explaining WHY a take failed and WHAT to fix. The
# centroid is a robust locator; the placement verdict is left to the diagnostic text and
# the learner's ear.


def drop_centroid_offset(v, p):
    """Negative-difference-squared weighted centroid of the fall around position p.

    Why a centroid and not argmin: a downstep is often spread across two adjacent diffs
    (the contour lands between morae). argmin then flips by a whole mora depending on which
    of the two happens to be marginally deeper, so native-to-native jitter looks far bigger
    than it really is. Weighting by (-diff)^2 keeps the estimate anchored to where the mass
    of the fall is.

    Neighbourhood: diff indices max(0, p-3) .. min(len, p+2), i.e. mora positions p-2..p+2.
    Returns (offset_in_morae, weight_sum); offset is centroid - p.
    """
    filled = _fill_isolated_nan(np.asarray(v, dtype=float))
    dv = np.diff(filled)
    lo = max(0, p - 3)
    hi = min(len(dv), p + 2)
    if hi <= lo:
        return float("nan"), 0.0
    idx = np.arange(lo, hi)
    w = np.maximum(0.0, -dv[idx]) ** 2
    tot = float(w.sum())
    if not np.isfinite(tot) or tot <= 1e-6:
        return float("nan"), 0.0
    centroid = float(((idx + 1) * w).sum() / tot)
    return centroid - p, tot


def judge(contour, template, cons_positions, threshold, use_gate=True,
          downstep_bounds=None, require_local=False, use_position=True,
          downstep_pos_bounds=None):
    """Verdict = global shape correlation, plus an optional LOCAL downstep check.

    The global term answers "is the overall contour the right shape"; it is dominated by
    the other morae (measured: a downstep displaced by 1-2 positions only drops it enough
    to be caught 28-41% of the time). The local term asks the sharper question -- at each
    consensus position, does the speaker actually fall at least as far as natives do?
    `downstep_bounds` comes from calibrate_local_downsteps.py (BUILD speakers only).

    require_local=False keeps the historical behaviour (global only); True makes a failed
    local check a failure overall.
    """
    if contour is None:
        return {"ok": None, "reason": "no contour"}
    if len(contour) != len(template):
        return {"ok": None, "reason": f"拍数不一致：你 {len(contour)} / 标准 {len(template)}"}
    st = np.asarray(contour, dtype=float)
    if not np.isfinite(st).any():
        # All morae unvoiced / untracked. nanmedian would raise All-NaN warnings and the
        # verdict would be meaningless, so say so instead.
        return {"ok": None, "reason": "全部拍无有效音高，无法判定",
                "n_outliers": 0, "n_total": len(st), "outlier_frac": 0.0}
    v = st - np.nanmedian(st)          # level is speaker-specific; shape is what we judge
    n_out = 0
    if use_gate:
        v, n_out = gate_contour(v)
    n_total = int(len(v))
    frac_out = (n_out / n_total) if n_total else 0.0
    ok = np.isfinite(v) & np.isfinite(template)
    if ok.sum() < 5:
        return {"ok": None, "reason": "有声音拍太少", "n_outliers": n_out,
                "n_total": n_total, "outlier_frac": frac_out}
    if use_gate and frac_out > OUTLIER_FRAC_LIMIT:
        # A heavily gated contour means the pitch track itself is unreliable -- typically
        # low-frequency loss from a high-pass filter or a narrow-band (telephone) mic.
        # Judging anyway would produce a confident false failure.
        return {"ok": None,
                "reason": (f"低频信号缺失，基频追踪不可靠（{n_out}/{n_total} 拍被判离群）；"
                           f"请检查麦克风是否开启了降噪/高通滤波"),
                "n_outliers": n_out, "n_total": n_total, "outlier_frac": frac_out}
    r = float(np.corrcoef(v[ok], template[ok])[0, 1])
    dr = delta_corr(v, template)
    observed = _downsteps(v)
    hit, miss = [], []
    for p in cons_positions:
        (hit if any(abs(g - p) <= 1 for g in observed) else miss).append(p)

    # ---- local downstep verification -------------------------------------------------
    local_detail, local_fail = [], []
    flat_downsteps = []
    if cons_positions:
        filled = _fill_isolated_nan(v)
        diffs = np.diff(filled)
        bounds = downstep_bounds
        if bounds is None or len(bounds) != len(cons_positions):
            bounds = [None] * len(cons_positions)
        pbounds = downstep_pos_bounds
        if pbounds is None or len(pbounds) != len(cons_positions):
            pbounds = [[-POS_BASE_TOL, POS_BASE_TOL]] * len(cons_positions)
        for p, b, pb in zip(cons_positions, bounds, pbounds):
            lo = max(0, p - 2)
            hi = min(len(diffs), p + 1)
            win = diffs[lo:hi] if hi > lo else np.array([])
            fin = win[np.isfinite(win)]
            got = float(fin.min()) if fin.size else float("nan")
            amp_ok = None if b is None else bool(np.isfinite(got) and got <= float(b))

            pos_ok = None
            offset = float("nan")
            plo, phi = (float(pb[0]), float(pb[1])) if pb else (-POS_BASE_TOL, POS_BASE_TOL)
            if use_position:
                offset, wsum = drop_centroid_offset(v, p)
                # no measurable fall in the neighbourhood => position cannot be verified
                pos_ok = bool(np.isfinite(offset) and plo <= offset <= phi)

            pos_fail = (use_position and pos_ok is False)
            local_detail.append({"pos": int(p), "got": got,
                                 "bound": None if b is None else float(b),
                                 "amp_ok": amp_ok,
                                 "centroid_offset": None if not np.isfinite(offset)
                                 else round(offset, 3),
                                 "pos_bound": [round(plo, 3), round(phi, 3)],
                                 "pos_ok": pos_ok})
            # High-confidence severity flag (not a gate): the consensus downstep is simply
            # absent. This is the error class the tool should shout about, because "never
            # dropped" is unambiguous while "dropped one mora early" is not.
            if (not np.isfinite(got)) or (got > FLAT_DROP_ST):
                flat_downsteps.append(int(p))
            if amp_ok is False or pos_fail:
                local_fail.append(int(p))

        local_fail_text = []
        for d in local_detail:
            if d["pos"] not in local_fail:
                continue
            if d["amp_ok"] is False:
                local_fail_text.append(
                    f"第{d['pos']}拍后降点幅度不足：最大降幅 {d['got']:+.2f} st，"
                    f"需 <= {d['bound']:+.2f} st")
            if d["pos_ok"] is False:
                off = d["centroid_offset"]
                if off is None:
                    local_fail_text.append(
                        f"第{d['pos']}拍后无有效下降，无法核验位置")
                else:
                    local_fail_text.append(
                        f"第{d['pos']}拍后降点质心偏移 {off:+.2f}拍"
                        f"（允许 [{d['pos_bound'][0]:+.2f}, {d['pos_bound'][1]:+.2f}]）")
        local_ok = (len(local_fail) == 0)
    else:
        local_ok = None
        local_fail_text = []

    ok_global = bool(r >= threshold)
    ok = bool(ok_global and local_ok) if (require_local and local_ok is not None) \
        else ok_global
    # Repair hints are DIAGNOSIS ONLY, never part of the pass/fail verdict: a single
    # misplaced downstep is caught only ~45-58% of the time by contour correlation, so it
    # must not be presented as a decision.
    hint = None
    dv = np.diff(_fill_isolated_nan(v))
    if len(dv) and np.isfinite(dv).any() and cons_positions:
        k = int(np.nanargmin(dv)) + 1
        near = min(cons_positions, key=lambda p: abs(p - k))
        if abs(near - k) > 1:
            hint = (f"你最大的降点在第 {k} 拍后，标准在第 {near} 拍后"
                    f"（{'偏早' if k < near else '偏晚'} {abs(near - k)} 拍）")
        else:
            extra = [g for g in observed
                     if not any(abs(g - p) <= 1 for p in cons_positions)]
            if extra:
                hint = f"第 {extra} 拍后的下降在标准里没有（多降了）"
    return {"ok": ok, "r": r, "delta_r": dr, "threshold": threshold,
            "ok_global": ok_global, "local_ok": local_ok,
            "local_detail": local_detail, "local_fail": local_fail,
            "local_fail_text": local_fail_text, "flat_downsteps": flat_downsteps,
            "n_outliers": n_out, "n_total": n_total, "outlier_frac": frac_out,
            "downsteps_observed": observed, "downsteps_expected": list(cons_positions),
            "downsteps_hit": hit, "downsteps_miss": miss, "hint": hint}


def print_verdict(utt, res, meta, source=None, verdict=True):
    m = (meta.get("sentences") or {}).get(utt, {}) or {}
    n_sp = m.get("n_speakers")
    sd = m.get("mean_sd_st")
    bits = []
    if n_sp:
        bits.append(f"模板来自 {n_sp} 位母语者")
    if isinstance(sd, (int, float)):
        bits.append(f"per-mora SD {sd:.2f} st")
    tail = f"  ({', '.join(bits)})" if bits else ""
    print(f"\n{utt}  {m.get('morae','?')} morae{tail}")
    if source:
        print(f"  标准来源：{source}")
    if res["ok"] is None:
        print(f"  判定：无法判定（{res['reason']}）")
        return
    if verdict:
        mark = "✅ 符合标准" if res["ok"] else "❌ 偏离标准"
        print(f"  轮廓相关系数 r = {res['r']:.3f}   阈值 {res['threshold']:.3f}  -> {mark}")
    else:
        # Correction mode: the product is accent correction, not scoring. A single global
        # number cannot tell a native from a learner on a PREDICTED standard (natives only
        # pass 53% at 0.82), so report the distance and let the correction act on it.
        print(f"  与标准的偏离 r = {res['r']:.3f}（1.000 = 完全一致；"
              f"越高越接近标准，本模式不做通过/不通过判定）")
    if "delta_r" in res and np.isfinite(res.get("delta_r", np.nan)):
        print(f"  差分（ΔF0）相关系数 = {res['delta_r']:.3f}（诊断用）")
    if res.get("n_outliers"):
        print(f"  离群门控：剔除 {res['n_outliers']}/{res['n_total']} 拍"
              f"（{res['outlier_frac']*100:.0f}%）")
    if res.get("local_detail"):
        print("  降点诊断（仅供参考，不参与判定）：")
        if res.get("flat_downsteps"):
            for p in res["flat_downsteps"]:
                d = next((x for x in res["local_detail"] if x["pos"] == p), None)
                need = f"，标准约需 {d['bound']:+.2f} st" if d and d["bound"] else ""
                print(f"    ⚠ 第{p}拍后几乎没有下降{need} —— 这一处降点是缺的")
        for d in res["local_detail"]:
            off = d["centroid_offset"]
            offs = "n/a" if off is None else f"{off:+.2f}"
            amp = "n/a" if d["bound"] is None else f"需 <= {d['bound']:+.2f}"
            print(f"    第{d['pos']:2d}拍后  降幅 {d['got']:+.2f} st（{amp}）"
                  f"  质心偏移 {offs} 拍（允许 "
                  f"[{d['pos_bound'][0]:+.2f}, {d['pos_bound'][1]:+.2f}]）")
    for t in res.get("local_fail_text") or []:
        print(f"  ✗ {t}")
    print(f"  标准的降点：第 {res['downsteps_expected']} 拍后")
    print(f"  你的降点  ：第 {res['downsteps_observed']} 拍后")
    if res["downsteps_miss"]:
        print(f"  漏掉的降点：第 {res['downsteps_miss']} 拍后（标准在这里要降下来）")
    # Only advise a repair when the verdict actually failed -- printing "修正方向" next to
    # a ✅ is contradictory, and a passing native always has some local wobble.
    if res["hint"] and not res["ok"]:
        print(f"  修正方向：{res['hint']}")


def selftest():
    """Held-out native must pass; a corrupted native must fail."""
    tmpl, meta = load_db()
    thr = meta.get("threshold", DEFAULT_THRESHOLD)
    utts = sorted(tmpl)
    print("=== held-out natives (should mostly PASS) ===")
    passes = tot = 0
    for u in utts:
        cons = meta["sentences"][u]["downsteps"]
        for s in ("jvs098", "jvs099", "jvs100"):
            v = jp.contour_from_jvs(s, u)
            if v is None:
                continue
            res = judge(v, tmpl[u], cons, thr)
            if res["ok"] is None:
                continue
            tot += 1
            passes += int(res["ok"])
    print(f"  {passes}/{tot} pass ({passes/max(tot,1)*100:.0f}%)")

    print("\n=== corrupted natives (should FAIL) ===")
    caught = tot2 = 0
    for u in utts[:5]:
        cons = meta["sentences"][u]["downsteps"]
        v = jp.contour_from_jvs("jvs098", u)
        if v is None or len(v) != len(tmpl[u]):
            continue
        base = v - np.nanmean(v)
        d = np.diff(base)
        k = int(np.argmin(d))
        shifted = base.copy()
        seg = shifted[k - 1:k + 3]
        shifted[k - 1:k + 3] = np.roll(seg, 2)
        flat = np.maximum.accumulate(base)
        for name, cand in (("downstep shifted 2 early", shifted),
                           ("flattened (no downstep)", flat)):
            res = judge(cand, tmpl[u], cons, thr)
            tot2 += 1
            caught += int(not res["ok"])
            print(f"  {u[:20]} {name:26} r={res['r']:+.3f} -> "
                  f"{'caught' if not res['ok'] else 'MISSED'}")
    print(f"\n  caught {caught}/{tot2} corrupted contours")
    return 0 if passes / max(tot, 1) >= 0.9 and caught == tot2 else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--from-cache", default=None)
    b.add_argument("--utts", type=int, default=10)
    c = sub.add_parser("check")
    c.add_argument("--utt", default=None,
                   help="JVS parallel100 id; omit for an arbitrary sentence")
    c.add_argument("--jvs-spk", default=None)
    c.add_argument("--wav", default=None)
    c.add_argument("--text", default=None,
                   help="transcript; required when --utt is absent or not in the 100-sentence DB")
    c.add_argument("--gender", default="mixed",
                   choices=["mixed", "auto", "male", "female"],
                   help="template DB to judge against. Default mixed: measured slightly more "
                        "precise than the gender-matched ones (0.930 vs 0.9273/0.9244 "
                        "held-out native r) because it has more builders. 'auto' picks by "
                        "the take's median F0 (>160 Hz = female).")
    sub.add_parser("selftest")
    a = ap.parse_args()

    if a.cmd == "build":
        build(from_cache=a.from_cache, utts=a.utts)
        return 0
    tmpl, meta = load_db()
    if a.cmd == "selftest":
        return selftest()

    # Gender-matched templates are OPT-IN, not the default, because measurement says the
    # mixed template is marginally more precise: held-out native mean r is 0.930 (mixed, 78
    # builders) versus 0.9273 (female, 40) and 0.9244 (male, 36). Fewer builders means a
    # noisier median, which offsets the reduced bias. Switching the default silently moved
    # the user's own take3 from 0.797 to 0.782, so the mixed standard stays the default.
    want = getattr(a, "gender", "mixed") or "mixed"
    if want == "auto":
        want = detect_gender(a.wav) if a.wav else None
    if want in ("male", "female"):
        tmpl, meta = load_db(want)
        print(f"  声线：{'女声' if want == 'female' else '男声'}"
              f"（--gender {want}，{meta.get('n_build_speakers')} 位建模板）")

    text = a.text or (jp.transcripts().get(a.utt) if a.utt else None)
    if a.utt and a.utt not in tmpl and not text:
        raise SystemExit(f"{a.utt} 不在模板库中（{len(tmpl)} 句），且没有 --text，无法判定")
    ref = resolve_reference(a.utt, text, tmpl, meta)

    if a.jvs_spk:
        if ref and ref["kind"] == "seq":
            raise SystemExit("--jvs-spk 需要 --utt（JVS 录音只对应 parallel100 的句子）")
        v = jp.contour_from_jvs(a.jvs_spk, a.utt)
        prepared = None
    elif a.wav:
        prepared = jp.prepare_learner_audio(a.wav)
        print(f"  输入已归一 -> {prepared}")
        try:
            lf = jp.lowfreq_ratio(prepared)
            if np.isfinite(lf) and lf < 0.12:
                # Calibrated on degradations of the same clean material: healthy speech
                # measures 0.238-0.259, a 180 Hz high-pass 0.166, heavy reverb 0.111,
                # a 300-3400 Hz band-limit 0.070. Only the extreme tail is flagged here,
                # because the outlier gate already rescues the moderate cases.
                print(f"  ⚠ 低频能量异常偏低（{lf:.2f}；正常约 0.24）。"
                      f"可能开启了麦克风降噪/高通滤波或电话窄带。"
                      f"音调判定已用离群门控补偿，但录原始音频会更准。")
        except Exception:
            pass
        heard = _asr_text(prepared)
        if heard and text:
            ok_text = text_matches(text, heard)
            print(f"  ASR 听到：{heard}")
            if ok_text is False:
                print("  ❌ 拒绝判定：录音内容与目标句子不符。")
                print(f"     目标：{text}")
                print("     强制对齐照样会「成功」（拍数永远对），但结论是假的，所以不判。")
                print("     是不是录成了另一句？可用 --utt 指定实际录的那句。")
                return 2
        if not text:
            raise SystemExit("需要 --text（或 --utt）才能对齐")
        v, score = jp.contour_from_audio(prepared, text)
        print(f"  CTC alignment score={score:.2f}")
        if v is None:
            print("  [!] 对齐失败：拍数与原句不符或全部清音，无法判定")
            return 2
    else:
        raise SystemExit("need --jvs-spk or --wav")

    if ref is None:
        raise SystemExit("无法确定判定标准：请提供 --utt 或 --text")

    # ---- tier 1: a short isolated word is a dictionary question, not a sentence one ----
    if ref["kind"] == "word":
        print("\n  [路由] 单词短句 -> 词级重音判定（不使用句级序列模型）")
        try:
            from accent_nucleus import describe
            for ln in describe(ref["text"]):
                print(f"  {ln}")
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] 词典重音获取失败：{e}")
        if prepared:
            try:
                from accent_report import utterance_lines
                lines = utterance_lines(prepared, ref["text"])
                if lines:
                    print("  词级对照：")
                    for ln in lines:
                        print(ln)
                else:
                    print("  词级对照：与你读的拍内形状一致")
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] 词级对照失败：{type(e).__name__}: {e}")
        print("\n  提示：短孤立词请用 scripts/accent_report.py 做完整词级判定")
        return 0

    name = a.utt if ref["kind"] == "native" else (a.text or "任意句")
    label = name if len(name) <= 40 else name[:38] + "…"
    res = judge(v, ref["contour"], ref["cons"], ref["threshold"],
                downstep_bounds=ref["bounds"], downstep_pos_bounds=ref["pbounds"])
    # tier 3 (predicted standard) runs in CORRECTION mode: no pass/fail. Measured honestly on
    # 15 real native nonpara30 takes, only 53% would "pass" at 0.820, so a verdict there is
    # noise dressed as a grade. tier 2 keeps the verdict because its measured template holds
    # 91% native fairness.
    do_verdict = (ref["kind"] == "native")
    print_verdict(label, res, {"sentences": {label: ref["entry"]}}, source=ref["source"],
                  verdict=do_verdict)
    if not do_verdict:
        return 0
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
