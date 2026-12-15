#!/usr/bin/env python3
"""Mora-duration analysis for the inbox pipeline.

Judging principle (revised 2026-12-14 after user feedback)
----------------------------------------------------------
What must be enforced is **each mora relative to the speaker's own average mora length**,
not the mora relative to a professional narrator's speed. Two consequences:

1. A beginner reading 1.5-2.2x slower than the JVS narrators is in a normal state.
   Within-sentence relative rhythm is what matters, so there is no "low confidence"
   downgrade for slow reading any more.

2. The reference must survive SHORT utterances. For a 2-mora phrase the sentence median
   is mathematically incapable of flagging anything: the two values are symmetric about
   their own median, so the maximum possible deviation is 1.5x, below the 1.6x threshold.
   A session-level baseline (the learner's own recent average mora length) fixes that by
   providing an external reference, and it is shrunk into the sentence median:

       baseline = (n * sentence_median + K * session_mora_ms) / (n + K)

MEASURED LIMIT (why the session baseline is applied only to n >= 5)
------------------------------------------------------------------
Splitting the baseline by "register" was tried and rejected on evidence. Isolated words
turned out to range 170-375 ms/mora among themselves (2.2x within the SAME register), so
a short-register baseline is too unstable to be trustworthy: using it flagged a correctly
pronounced たまご as "偏短". Meanwhile a 3-mora word's own median already works, because
the median of 3 values can be far from all of them (こころ's 430 ms vs 135 ms was caught
at 1.72x / 0.54x).

So:
  * n >= 5  -> sentence median shrunk toward the session baseline
  * n == 3,4 -> sentence median alone (catches internal imbalance; no register claim)
  * n <= 2  -> measurements are reported but NOT judged, and the report says why
"""
import json
import os
import sys
import time

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from p5_edit import expected_ms  # noqa: E402
from mora_check_strict import (mora_groups, trim_onset, trim_offset, PAUSE, SPECIAL,  # noqa: E402
                               VOWELS, RATIO_LO, RATIO_HI, FINAL_RATIO_HI)

DEFAULT_CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
SESSION_PATH = os.path.join(AC, "dataset", "session_baseline.json")

SHRINK_K = 3.0                 # pseudo-count weight of the session baseline
MIN_MORAE_FOR_BASELINE = 5     # only these feed / use the session baseline
MIN_MORAE_TO_JUDGE = 3         # below this, measure but do not judge
BASELINE_WINDOW = 10


# --------------------------------------------------------------- session baseline
def _empty_session():
    return {"recent_mora_ms": [], "speaker_mora_ms": None, "n": 0}


def load_session(path=SESSION_PATH):
    empty = _empty_session()
    if not os.path.exists(path):
        return empty
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return empty
    if not isinstance(d, dict):
        return empty
    d.setdefault("recent_mora_ms", [])
    d.setdefault("speaker_mora_ms", None)
    d.setdefault("n", len(d["recent_mora_ms"]))
    return d


def update_session(med_meas_ms, n_morae, path=SESSION_PATH,
                   window=BASELINE_WINDOW, min_morae=MIN_MORAE_FOR_BASELINE):
    """Fold one utterance's median mora length into the learner's session baseline.

    Only connected-speech utterances (n >= min_morae) contribute: isolated words are
    elicited at a systematically different tempo and were measured to vary 2.2x among
    themselves, so mixing them in would corrupt the reference.

    Uses the MEDIAN of recent utterances rather than the mean, so one badly aligned or
    unusually slow take cannot move the baseline much.
    """
    d = load_session(path)
    recent = list(d.get("recent_mora_ms") or [])
    if n_morae >= min_morae and med_meas_ms and med_meas_ms > 0:
        recent.append(round(float(med_meas_ms), 1))
        recent = recent[-window:]
    spk = float(np.median(recent)) if recent else None
    out = {"recent_mora_ms": recent, "speaker_mora_ms": spk, "n": len(recent),
           "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------- analysis
def analyze(wav, text, ckpt=DEFAULT_CTC, session=None, final_mora_exempt=True):
    """Return (report_lines, flagged, stats).

    flagged = [(phone, actual_ms, ratio, tag)]; ratio is relative to the chosen baseline.
    stats   = {n_morae, med_meas, baseline_ms, speaker_mora_ms, tempo, judged}
    """
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(wav, text, ckpt)
    exp = expected_ms(text)
    all_phones = [q["phone"] for q in phones_from_text(text)]
    if len(all_phones) != len(exp):
        return [f"  モーラ时长：跳过（预期序列长度 {len(exp)} 与音素 {len(all_phones)} 不一致）"], [], {}

    pairs = [(ph, v) for ph, v in zip(all_phones, exp) if ph not in PAUSE]
    groups = mora_groups(spans)
    if len(pairs) != sum(len(g) for g in groups):
        return [f"  モーラ时长：跳过（对齐音素数 {sum(len(g) for g in groups)}"
                f" 与预期 {len(pairs)} 不一致）"], [], {}

    rows, idx = [], 0
    for gi, g in enumerate(groups):
        n = len(g)
        chunk = pairs[idx: idx + n]
        if [c[0] for c in chunk] != [s["phone"] for s in g]:
            idx += n
            continue
        e = sum(c[1] for c in chunk)
        start = g[0]["start"]
        if gi == 0:
            start = trim_onset(y, sr, start, g[-1]["end"])
        d = (g[-1]["end"] - start) * 1000
        idx += n
        if e > 10:
            rows.append((g, round(d), round(e)))

    if not rows:
        return ["  モーラ时长：无可分析数据"], [], {}

    # Trailing silence belongs to neither mora: for short utterances it lands inside the
    # LAST mora and inflates it badly (はし measured 382 ms/mora before this trim).
    g_last, d_last, e_last = rows[-1]
    end = trim_offset(y, sr, g_last[0]["start"], g_last[-1]["end"])
    rows[-1] = (g_last, round((end - g_last[0]["start"]) * 1000), e_last)

    n = len(rows)
    med_meas = float(np.median([r[1] for r in rows]))
    spk = None
    if n >= MIN_MORAE_FOR_BASELINE and session:
        spk = session.get("speaker_mora_ms")
        if spk is not None and spk <= 0:
            spk = None

    if spk:
        bl = (n * med_meas + SHRINK_K * float(spk)) / (n + SHRINK_K)
        src = (f"句中位 {med_meas:.0f}ms 与你的会话基线 {spk:.0f}ms 收缩加权"
               f"（n={n}）→ 基准 {bl:.0f}ms")
    else:
        bl = med_meas
        src = f"句中位 {med_meas:.0f}ms（句内比较）"

    long_med = (session or {}).get("speaker_mora_ms")
    tempo = (med_meas / float(long_med)) if (long_med and long_med > 0) else None
    lines = [f"  モーラ时长：{n} 拍，{src}"]
    if tempo is not None:
        # Slow reading is legal. Report tempo as context, never as a warning.
        lines.append(f"    语速 = 你会话常态的 {tempo:.2f} 倍"
                     f"（初学者 1.5–2.2x 属正常，不判错）")

    judged = n >= MIN_MORAE_TO_JUDGE
    flagged = []
    last = n - 1
    for i, (g, d, e) in enumerate(rows):
        ph = g[0]["phone"]
        rel = d / bl if bl > 0 else float("nan")
        final = i == last
        hi = FINAL_RATIO_HI if (final and final_mora_exempt) else RATIO_HI
        ctx = f"（模型预期 {e}ms）"
        if not judged:
            # 2-mora phrases: the median is symmetric, so no threshold can be exceeded.
            # Report the measurement and be explicit that it is not a verdict.
            lines.append(f"    {ph:4} 实测{d:4}ms / 基准{bl:4.0f}ms = {rel:4.2f}x{ctx}")
            continue
        if rel > hi:
            if final:
                lines.append(f"    {ph:4} 实测{d:4}ms / 基准{bl:4.0f}ms = {rel:4.2f}x  "
                             f"句末延长（不判为错误）{ctx}")
                continue
            flagged.append((ph, d, rel, "偏长/多读"))
            lines.append(f"    {ph:4} 实测{d:4}ms / 基准{bl:4.0f}ms = {rel:4.2f}x  "
                         f"偏长/多读{ctx}")
        elif rel < RATIO_LO:
            flagged.append((ph, d, rel, "偏短/漏读"))
            lines.append(f"    {ph:4} 实测{d:4}ms / 基准{bl:4.0f}ms = {rel:4.2f}x  "
                         f"偏短/漏读{ctx}")

    if not judged:
        lines.append(f"    注：{n} 拍过短，中位数对称（最大只能到 1.5 倍），无法判定；"
                     f"以上仅为实测值")
    elif not flagged:
        lines.append("    未发现异常拍")

    stats = {"n_morae": n, "med_meas": round(med_meas, 1), "baseline_ms": round(bl, 1),
             "speaker_mora_ms": spk, "tempo": None if tempo is None else round(tempo, 3),
             "judged": judged}
    return lines, flagged, stats


if __name__ == "__main__":
    wav = sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/自研模型/test-audio/前に進んでください.wav"
    text = sys.argv[2] if len(sys.argv) > 2 else "まえにすすんでください"
    sess = load_session()
    ls, fl, st = analyze(wav, text, session=sess)
    print("\n".join(ls))
    print(f"\n[stats] {st}")
