#!/usr/bin/env python3
"""③ final: strictly aligned per-mora duration check.

Hard guarantees:
  * expected durations are filtered to the SAME phone set that mora_groups consumes
  * an assertion checks the lengths match
  * every mora slice is verified phone-by-phone before its expected sum is used
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402
from p5_edit import expected_ms  # noqa: E402

VOWELS = set("a i u e o I U".split())
SPECIAL = {"cl", "N"}
PAUSE = {"sil", "pau"}
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
RATIO_LO, RATIO_HI = 0.6, 1.6
# The utterance-final mora is lengthened universally; judging it with the ordinary bound
# produced a false "too long" flag on every sentence.
FINAL_RATIO_HI = 2.2


def mora_groups(spans):
    groups, cur = [], []
    for s in spans:
        ph = s["phone"]
        if s["start"] is None or ph in PAUSE:
            continue
        if ph in SPECIAL:
            if cur:
                groups.append(cur)
                cur = []
            groups.append([s])
            continue
        if ph in VOWELS:
            cur.append(s)
            groups.append(cur)
            cur = []
        else:
            cur.append(s)
    if cur:
        groups.append(cur)
    return groups


def trim_onset(y, sr, t0, t1, rel=0.05):
    """Move the start forward to the first frame whose energy exceeds rel*peak.

    The aligner hands the leading silence to the first phoneme, which made every
    utterance's first mora look 2-3x too long.
    """
    a, b = int(t0 * sr), int(t1 * sr)
    seg = np.abs(y[a:b])
    if len(seg) < 64:
        return t0
    win = max(1, int(0.005 * sr))
    env = np.array([seg[i:i + win].max() for i in range(0, len(seg) - win, win)])
    if not len(env):
        return t0
    thr = env.max() * rel
    idx = np.where(env > thr)[0]
    if not len(idx):
        return t0
    return a / sr + idx[0] * win / sr


def trim_offset(y, sr, t0, t1, rel=0.05):
    """Move the END back to the last frame whose energy exceeds rel*peak.

    The mirror image of trim_onset. It matters most for SHORT utterances: an isolated
    two-mora word has trailing silence absorbed into its final mora, which inflated the
    measured mora length to 382 ms for はし (a word whose morae are ~150 ms). With only
    one or two morae that single bad value becomes the whole baseline.
    """
    a, b = int(t0 * sr), int(t1 * sr)
    seg = np.abs(y[a:b])
    if len(seg) < 64:
        return t1
    win = max(1, int(0.005 * sr))
    env = np.array([seg[i:i + win].max() for i in range(0, len(seg) - win, win)])
    if not len(env):
        return t1
    thr = env.max() * rel
    idx = np.where(env > thr)[0]
    if not len(idx):
        return t1
    return a / sr + (idx[-1] + 1) * win / sr


def check(name, text):
    p = os.path.join("/mnt/d/自研模型/test-audio", name)
    if not os.path.exists(p):
        p = os.path.join(AC, "my_shadowing_16k", name)
    if not os.path.exists(p):
        print(f"  {name}: missing")
        return None
    import soundfile as sf
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    spans, _ = align(p, text, CTC)
    exp = expected_ms(text)
    all_phones = [q["phone"] for q in phones_from_text(text)]
    assert len(all_phones) == len(exp), f"phone/expected length mismatch {len(all_phones)} vs {len(exp)}"

    pairs = [(ph, v) for ph, v in zip(all_phones, exp) if ph not in PAUSE]
    groups = mora_groups(spans)
    n_exp = len(pairs)
    n_grp = sum(len(g) for g in groups)
    assert n_exp == n_grp, f"音素序列长度不一致: {n_exp} vs {n_grp}"

    rows, idx = [], 0
    for gi, g in enumerate(groups):
        n = len(g)
        chunk = pairs[idx: idx + n]
        assert [c[0] for c in chunk] == [s["phone"] for s in g], \
            f"phone mismatch at {idx}: {[c[0] for c in chunk]} vs {[s['phone'] for s in g]}"
        e = sum(c[1] for c in chunk)
        start = g[0]["start"]
        if gi == 0:
            start = trim_onset(y, sr, start, g[-1]["end"])
        d = (g[-1]["end"] - start) * 1000
        idx += n
        if e > 10:
            rows.append((g[0]["phone"], round(d), round(e), d / e))
    if not rows:
        return None
    med = float(np.median([r[3] for r in rows]))
    print(f"  {name}  morae={len(rows)}  句中位比值={med:.2f}")
    flagged = []
    for ph, d, e, r in rows:
        rel = r / med
        if rel > RATIO_HI:
            flagged.append((ph, d, e, rel, "偏长/多读"))
        elif rel < RATIO_LO:
            flagged.append((ph, d, e, rel, "偏短/漏读"))
    if not flagged:
        print("      无异常")
    for ph, d, e, rel, tag in flagged:
        print(f"      {ph:4} 实测{d:4}ms 预期{e:4}ms 相对{rel:.2f}x  {tag}")
    print(f"      首拍 {rows[0][0]}: 实测{rows[0][1]}ms 预期{rows[0][2]}ms")
    return flagged


if __name__ == "__main__":
    print("=== ③ 严格对齐后的异常检测 ===")
    for name, text in [
        ("インターネットってなに1.wav", "インターネットってなに"),
        ("インターネットってなに2.wav", "インターネットってなに"),
        ("後ろにみってください.wav", "うしろにみってください"),
        ("後ろに見てください.wav", "うしろにみてください"),
        ("前に進んでください.wav", "まえにすすんでください"),
    ]:
        check(name, text)
