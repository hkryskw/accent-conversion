#!/usr/bin/env python3
"""Per-word accent report: what the standard requires vs what you actually said.

This is the product-facing half of ①. `accent_detect.py` gives a pass/fail tally; this
gives the learner something actionable -- the target L/H shape per mora and the observed
one, so a wrong pitch can be corrected rather than merely scored.

Standard comes from OpenJTalk's NJD `acc` (see accent_nucleus). For an isolated word,
平板 and 尾高 are indistinguishable inside the word (both stay high to the last mora),
so the report says so instead of pretending to separate them.
"""
import argparse
import os
import sys

import numpy as np
import parselmouth
import pyopenjtalk
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_nucleus import words as accent_words  # noqa: E402
from align_phones import align                    # noqa: E402

CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
VOWELS = set("a i u e o I U".split())
DROP_ST = 1.4          # semitones; a smaller fall is not a downstep


def mora_f0(path, text):
    """Per-mora median F0 (Hz); NaN where a mora has too few voiced frames."""
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(path, text, CTC)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=400, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    groups, cur = [], []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        cur.append(s)
        if s["phone"] in VOWELS or s["phone"] in ("N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        a, b = g[0]["start"], g[-1]["end"]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        out.append(float(np.median(f0[m])) if m.sum() >= 2 else np.nan)
    return np.array(out)


def observed_shape(hz):
    """L/H per mora from the measured contour, using the largest fall as the downstep."""
    if len(hz) < 2:
        return None, None, 0
    st = 12 * np.log2(hz / 100.0)
    d = np.diff(st)
    k = int(np.argmin(d))
    drop = float(d[k])
    shape = []
    for i in range(len(hz)):
        shape.append("H" if i <= k else "L")
    # if there is no real fall, everything from mora 1 on is H (rise or flat)
    if drop > -DROP_ST:
        shape = ["L"] + ["H"] * (len(hz) - 1)
        pos = 0
    else:
        pos = k + 1
    return shape, drop, pos


def report(path, word, verbose=True):
    ws = accent_words(word)
    if not ws:
        return None
    rec = ws[0]
    kana = pyopenjtalk.g2p(word, kana=True)
    hz = mora_f0(path, kana)
    n_std, acc = rec["mora_n"], rec["acc"]
    std_shape = rec["pattern"]
    obs, drop, pos = observed_shape(hz)

    exp_pos = rec["internal_drop"]
    ok = None
    if obs is not None and len(obs) == len(std_shape):
        ok = (exp_pos == 0 and pos == 0) or (exp_pos != 0 and pos == exp_pos)

    if verbose:
        print(f"\n{os.path.basename(path)}   「{word}」  {kana}")
        print(f"  标准：{rec['kind_ja']}(acc={acc}, {n_std}拍)   "
              f"应为 {'-'.join(std_shape)}")
        print(f"  实测：{'-'.join(obs) if obs else 'n/a'}   "
              f"降点={'无' if pos == 0 else f'第{pos}拍后'}   "
              f"(" + " ".join("nan" if not np.isfinite(v) else f"{v:.0f}"
                              for v in hz) + " Hz)")
        if ok is None:
            print("  判定：无法判定（拍数不一致）")
        elif ok:
            print("  判定：✅ 符合标准")
        else:
            if exp_pos == 0:
                print(f"  判定：❌ 标准在这里不该有下降，但你多了一个下降（第{pos}拍后）")
            elif pos == 0:
                print(f"  判定：❌ 缺少下降，应在第{exp_pos}拍后降 "
                      f"→ 目标 {'-'.join(std_shape)}")
            else:
                print(f"  判定：❌ 降点位置错，应在第{exp_pos}拍后，"
                      f"实际第{pos}拍后 → 目标 {'-'.join(std_shape)}")
        if rec["kind"] == "odaka":
            print("  注：尾高型单词内部不下降，下降落在后续助词上；"
                  "单念这个词时与平板无法区分。")
    return {"file": os.path.basename(path), "word": word, "kind": rec["kind_ja"],
            "acc": acc, "std": "-".join(std_shape),
            "obs": "-".join(obs) if obs else "n/a",
            "pos": pos, "exp_pos": exp_pos, "ok": ok, "hz": hz}


def _aligned_mora_f0(path, text):
    """(per-mora median F0, mora phone-groups) for the whole utterance, aligned once."""
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(path, text, CTC)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=400, time_step=0.005)
    xs, f0 = p.xs(), p.selected_array["frequency"]
    groups, cur = [], []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        cur.append(s)
        if s["phone"] in VOWELS or s["phone"] in ("N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    hz = []
    for g in groups:
        a, b = g[0]["start"], g[-1]["end"]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        hz.append(float(np.median(f0[m])) if m.sum() >= 2 else np.nan)
    return np.array(hz), groups


def _sentence_level_lines(path, text):
    """Multi-word sentence: judge the whole contour against the BiGRU-derived standard.

    Returns report lines (never raises) so the inbox pipeline keeps running even when the
    predictor or the alignment is unavailable.
    """
    try:
        from seq_contour_predictor import predict_with_downsteps
        from sentence_standard import SEQ_THRESHOLD
    except Exception as e:  # noqa: BLE001
        return [f"  重音：句级标准不可用（{type(e).__name__}: {e}）"]
    try:
        pred, downsteps, _morae = predict_with_downsteps(text)
    except Exception as e:  # noqa: BLE001
        return [f"  重音：句级标准生成失败（{type(e).__name__}: {e}）"]
    try:
        hz, groups = _aligned_mora_f0(path, text)
    except Exception as e:  # noqa: BLE001
        return [f"  重音：句级对照跳过（对齐失败 {type(e).__name__}）"]
    if len(hz) != len(pred):
        return [f"  重音：句级对照跳过（对齐拍数 {len(hz)} 与标准 {len(pred)} 不一致）"]
    # _aligned_mora_f0 returns Hz. Correlation is scale-invariant but the reported
    # "standard X st / you Y st" line is not: differencing raw Hz printed nonsense such as
    # -42.89 st. Convert to semitones first.
    v = 12.0 * np.log2(np.clip(np.asarray(hz, dtype=float), 1e-6, None) / 100.0)
    ok = np.isfinite(v)
    if ok.sum() < 5:
        return ["  重音：句级对照跳过（有声音的拍太少）"]
    r = float(np.corrcoef(v[ok] - np.nanmean(v[ok]), pred[ok])[0, 1])
    verdict = "符合" if r >= SEQ_THRESHOLD else "偏离"
    lines = [f"  重音：句级标准 BiGRU 预测，轮廓相关 r = {r:+.3f}"
             f"（阈值 {SEQ_THRESHOLD:.3f}）-> {verdict}"]
    if downsteps:
        lines.append(f"        标准在此处降点：第 {downsteps} 拍后")
    # biggest local gap, so the message is actionable rather than just a number
    if len(v) > 1:
        d_obs = np.diff(v)
        d_exp = np.diff(pred)
        if np.isfinite(d_obs).any():
            k = int(np.nanargmax(np.abs(d_obs - d_exp)))
            lines.append(f"        最大偏差在第 {k+1}-{k+2} 拍之间："
                         f"标准 {d_exp[k]:+.2f} st，你 {d_obs[k]:+.2f} st")
    return lines


def utterance_lines(path, text):
    """Report lines for every content word of an utterance (used by process_inbox).

    Only valid for SINGLE-WORD utterances. OpenJTalk's `acc` is the word's dictionary
    accent, but connected speech is organised by ACCENT PHRASE: a word merges with the
    particles after it, the downstep fires at the phrase's nucleus, and pitch also
    declines steadily across a phrase. Comparing a word-level standard against a
    phrase-level realisation therefore produces false "you dropped pitch where you
    shouldn't have" verdicts -- measured on まえにすすんでください, where すすん falls
    132 -> 118 Hz purely from declination.

    Phrase-level accent needs accent-phrase grouping plus declination removal. Until
    that exists, say so rather than emit a confident wrong verdict.
    """
    recs = accent_words(text)
    if not recs:
        return []
    if len(recs) > 1:
        # Word-level dictionary accent cannot judge connected speech: a word merges with its
        # particles into an accent phrase, the downstep fires at the phrase nucleus, and
        # pitch declines across the phrase (measured: すすん falls 132 -> 118 Hz purely from
        # declination). So for multi-word sentences switch to the SENTENCE standard produced
        # by the mora-level BiGRU predictor (held-out mean r 0.890), instead of the old
        # "not implemented" placeholder.
        return _sentence_level_lines(path, text)

    hz, groups = _aligned_mora_f0(path, text)
    total = sum(r["mora_n"] for r in recs)
    if len(hz) != total or len(groups) != total:
        return [f"  重音：跳过（对齐拍数 {len(hz)} 与词典拍数 {total} 不一致）"]

    lines, idx = [], 0
    for r in recs:
        n = r["mora_n"]
        seg = hz[idx: idx + n]
        idx += n
        if n < 2 or not np.all(np.isfinite(seg)):
            continue
        obs, drop, pos = observed_shape(seg)
        exp_pos = r["internal_drop"]
        ok = (exp_pos == 0 and pos == 0) or (exp_pos != 0 and pos == exp_pos)
        if ok:
            continue
        shown = " ".join(f"{v:.0f}" for v in seg)
        if exp_pos == 0:
            lines.append(f"    {r['surface']:6} {r['kind_ja']}({r['acc']}) 不应有下降，"
                         f"你多降到第{pos}拍后  [{shown} Hz]")
        elif pos == 0:
            lines.append(f"    {r['surface']:6} {r['kind_ja']}({r['acc']}) 缺少下降，"
                         f"应在第{exp_pos}拍后降 → 目标 {'-'.join(r['pattern'])}  "
                         f"[{shown} Hz]")
        else:
            lines.append(f"    {r['surface']:6} {r['kind_ja']}({r['acc']}) 降点应第"
                         f"{exp_pos}拍后，实际第{pos}拍后 → 目标 "
                         f"{'-'.join(r['pattern'])}  [{shown} Hz]")
    if not lines:
        lines = ["    各词重音均符合标准"]
    return lines


CASES = [
    ("橋.wav", "橋"), ("箸.wav", "箸"),
    ("kokoro_correct.wav", "こころ"), ("kokoro_error.wav", "こころ"),
    ("tamago_correct.wav", "たまご"), ("tamago_error.wav", "たまご"),
    ("imouto_correct.wav", "いもうと"), ("imouto_error.wav", "いもうと"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav")
    ap.add_argument("--word")
    ap.add_argument("--all", action="store_true", help="run the built-in 8-file set")
    a = ap.parse_args()

    if a.wav and a.word:
        report(a.wav, a.word)
        sys.exit(0)

    inbox = os.path.join(AC, "test_inbox")
    print("=" * 78)
    print("重音核对：标准（OpenJTalk NJD acc）vs 你的录音")
    print("=" * 78)
    res = []
    for name, word in CASES:
        p = os.path.join(inbox, name)
        if not os.path.exists(p):
            print(f"\n{name}: missing")
            continue
        r = report(p, word)
        if r:
            res.append(r)

    print()
    print("=" * 78)
    print(f"{'file':22} {'词':>5} {'标准':>7} {'应':>8} {'实测':>8} {'判定':>4}")
    print("-" * 78)
    ok = 0
    for r in res:
        ok += int(bool(r["ok"]))
        mark = "OK" if r["ok"] else "✗"
        print(f"{r['file']:22} {r['word']:>5} {r['kind']:>7} {r['std']:>8} "
              f"{r['obs']:>8} {mark:>4}")
    print("-" * 78)
    print(f"符合标准 {ok}/{len(res)}")
