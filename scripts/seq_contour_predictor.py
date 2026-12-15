#!/usr/bin/env python3
"""Production wrapper for the mora-level BiGRU contour predictor.

Loads dataset/prosody_seq_probe/model_final.pt (held-out mean r = 0.890, p10 = 0.823 on
20 sentences the model never saw) and exposes one call:

    predict_sentence_contour(text) -> np.ndarray   # per-mora, mean-centred semitones

Mora segmentation and feature encoding are imported from probe_mora_seq rather than
re-implemented. That is deliberate: those are the exact functions the reported 0.890 was
measured with (including the pause filtering and the mora-final closing rule), so the
production contour cannot silently drift away from the validated model. Verified against
the templates: 99/100 sentences produce the same mora count as the native median contour.

Scope: multi-word sentences. For a single short word use the dictionary accent
(accent_nucleus) -- a sentence-level model judging a 2-mora isolated word gets the
atamadaka drop wrong (measured: 箸 -0.06 st instead of a real fall, 雨 reversed).
"""
import os
import sys

import numpy as np

AC = os.environ.get("ACCENT_ROOT", "/mnt/d/自研模型/accent-conversion")
sys.path.insert(0, os.path.join(AC, "scripts"))

WEIGHTS = os.path.join(AC, "dataset", "prosody_seq_probe", "model_final.pt")
DOWNSTEP_ST = -3.5          # a fall this deep between adjacent morae counts as a downstep

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        import torch
        from probe_mora_seq import MoraGRU
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(f"缺少序列模型权重：{WEIGHTS}")
        m = MoraGRU()
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        m.eval()
        _MODEL = m
    return _MODEL


def predict_sentence_contour(text, return_morae=False):
    """Per-mora relative pitch in semitones, mean-centred over the morae.

    Same convention as the native templates in jvs_sentence_std_100.npz: one value per
    mora (pauses excluded), speaker-independent because the level is removed.
    """
    import torch
    from probe_mora_seq import mora_arrays, text_morae

    morae, _per_phone = text_morae(text)
    if morae is None:
        raise ValueError(f"无法把文本切成拍：{text!r}")
    k, p, nm = mora_arrays(morae)
    m = _model()
    with torch.no_grad():
        v = m(torch.from_numpy(k[None]), torch.from_numpy(p[None]),
              torch.from_numpy(nm[None]))[0].numpy().astype(float)
    v = v - v.mean()
    return (v, morae) if return_morae else v


def contour_downsteps(contour, thr=DOWNSTEP_ST):
    """Positions (1-based mora index, "after mora p") whose fall is at least `thr` deep."""
    c = np.asarray(contour, dtype=float)
    d = np.diff(c)
    return [int(i + 1) for i in range(len(d)) if np.isfinite(d[i]) and d[i] <= thr]


def predict_with_downsteps(text):
    v, morae = predict_sentence_contour(text, return_morae=True)
    return v, contour_downsteps(v), morae


if __name__ == "__main__":
    import json
    for t in ("スマートフォンからフィーチャーフォンまでマルチデバイスに対応",
              "まえにすすんでください",
              "コンピュータゲームのメーカーや、業界団体などに関連する人物のカテゴリ。"):
        v, ds, morae = predict_with_downsteps(t)
        print("=" * 72)
        print(t)
        print(f"  morae {len(v)}  downsteps {ds}")
        print("  " + " ".join(f"{x:+.2f}" for x in v))
    json.dump({}, open(os.devnull, "w"))
