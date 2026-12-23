#!/usr/bin/env python3
"""Japanese pitch-accent repair — public API.

This is the packaged entry point. It wraps the verified pipeline (PSOLA time-domain pitch
moving, 100 ms cosine buffer, phase-aligned equal-power splicing, optional style matching to
the closest of 97 JVS narrators) behind a small, stable interface.

Defaults = ONE-PASS FULL correction with the transparent PSOLA engine:
    engine="psola"      (time-domain grain moving; untouched regions stay bit-exact and
                         sound like the original. "world" re-estimates the spectral
                         envelope and changes the waveform even with zero correction;
                         "bigvgan" is experimental and can buzz on quiet recordings)
    strength=1.0
    max_shift_st=8.0    (full course correction, single pass; do NOT iterate full)
    style=True          (target contour rescaled to the closest JVS narrator's pitch span)
    curve="linear"      (or "log": sign(f)*tau*ln(1+|f|/tau), compresses large excursions)

Quick start (Python):
    from accent_api import repair_file
    info = repair_file("take.wav", "心からの自信が満ちた", "take_fixed.wav")
    print(info["r_before"], info["r_after"], info["final_dur_s"])

Command line:
    python accent_api.py repair  --wav take.wav --text "心からの自信が満ちた" --out fixed.wav
    python accent_api.py analyze --wav take.wav --text "心からの自信が満ちた"

The input audio can be any format soundfile/ffmpeg can decode; the output keeps the input
sample rate and its exact duration (no audio splitting, no time warping).
"""
import argparse
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ACCENT_ROOT", ROOT)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

STYLE_DB = os.path.join(ROOT, "dataset", "jvs100_style_vectors.npz")
DEFAULT_ENGINE = "psola"
DEFAULT_STRENGTH = 1.0
DEFAULT_MAX_SHIFT_ST = 8.0


# --------------------------------------------------------------------------- helpers
def split_sentences(text):
    """Split a paragraph into sentences on 。！？ (each becomes one prediction part)."""
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?])", text)]
    return [p for p in parts if p] or [text]


def _align_and_analyse(wav, full_text):
    """Run CTC alignment and the speaker-profile analysis once and share the result."""
    import extract_speaker_profile as ESP
    from align_phones import align

    prep = jp.prepare_learner_audio(wav)
    spans_dict, score = align(prep, full_text, SR.CKPT)
    spans = [(s["start"], s["end"], s["phone"]) for s in spans_dict
             if s["start"] is not None]
    y, sr = ESP._load_wav(prep)
    tp, pv, vec, n_mora = ESP.analyse(y, sr, spans)
    return {"prep": prep, "spans": spans, "ctc_score": float(score),
            "timbre": tp, "prosody": pv, "vector": vec, "n_mora": n_mora}


def _style_target(parts, analysis):
    """BiGRU target contour rescaled to the closest JVS narrator's mora-level pitch span."""
    import extract_speaker_profile as ESP
    from seq_contour_predictor import predict_sentence_contour

    db = np.load(STYLE_DB, allow_pickle=True)
    ids = [str(x) for x in db["speaker_ids"]]
    z = ESP._standardise(analysis["vector"], db["scaler_mean"], db["scaler_std"])
    sims = db["prosody_vectors"] @ z
    order = np.argsort(-sims)
    top3 = [{"speaker": ids[int(i)], "cosine": float(sims[i])} for i in order[:3]]
    idx = int(order[0])
    mora_span = None
    if "mora_span_st" in db.files:
        mora_span = float(db["mora_span_st"][idx])

    pred = np.concatenate([predict_sentence_contour(t) for t in parts])
    pred = pred - np.nanmedian(pred)
    tgt_span = float(np.nanpercentile(pred, 90) - np.nanpercentile(pred, 10))
    scale = (mora_span / tgt_span) if (mora_span and tgt_span > 1e-6) else 1.0
    info = {
        "matched": ids[idx],
        "cosine": float(sims[idx]),
        "top3": top3,
        "matched_mora_span_st": mora_span,
        "target_span_st": tgt_span,
        "scale": float(scale),
    }
    return pred * scale, info


# --------------------------------------------------------------------------- public API
def match_speakers(wav, text=None, top_k=3):
    """Speaker profile + the closest JVS narrators by prosody style (10-D, no absolute F0)."""
    parts = split_sentences(text) if text else []
    full = "".join(parts)
    analysis = _align_and_analyse(wav, full)
    db = np.load(STYLE_DB, allow_pickle=True)
    import extract_speaker_profile as ESP
    z = ESP._standardise(analysis["vector"], db["scaler_mean"], db["scaler_std"])
    sims = db["prosody_vectors"] @ z
    order = np.argsort(-sims)[:top_k]
    ids = [str(x) for x in db["speaker_ids"]]
    return {
        "ctc_score": analysis["ctc_score"],
        "morae": analysis["n_mora"],
        "timbre_profile": analysis["timbre"],
        "prosody_raw": analysis["prosody"],
        "prosody_vector": [float(v) for v in z],
        "matches": [{"speaker": ids[int(i)], "cosine": float(sims[i])} for i in order],
    }


def repair_file(wav, text=None, out=None, *, text_parts=None, engine=DEFAULT_ENGINE,
                strength=DEFAULT_STRENGTH, max_shift_st=DEFAULT_MAX_SHIFT_ST,
                style=True, curve="linear", tau_st=1.0, deadzone_st=0.0, verbose=False):
    """Repair one recording's pitch-accent contour.

    Parameters
    ----------
    wav : path to the recording (any format ffmpeg/soundfile reads; mono or stereo).
    text : transcript. Multi-sentence text is split on 。！？ into prediction parts.
    out : output WAV path (default: <input>_fixed.wav).
    text_parts : optional explicit list of sentence strings (overrides `text`).
    engine : "psola" (default) | "world" | "bigvgan" (experimental, can buzz).
    strength, max_shift_st : applied offset = strength * clip(field, ±max_shift_st).
        Defaults 0.6 / 2.5 -> at most ±1.5 st; raise only for large deviations.
    style : rescale the predicted target to the closest JVS narrator's pitch span.
    curve : "linear" (default) or "log" (log-compressed response).
    tau_st : scale for the log curve (semitones).
    deadzone_st : ignore fields below this magnitude (semitones).

    Returns a dict: r_before, r_after, base_hz_before, target_median_hz, final_dur_s,
    source, engine, strength, max_shift_st, style (...), out.
    """
    parts = list(text_parts) if text_parts else split_sentences(text)
    if not parts:
        raise ValueError("text (or text_parts) is required")
    full = "".join(parts)
    out = out or os.path.splitext(wav)[0] + "_fixed.wav"

    style_info = None
    target = None
    if style:
        analysis = _align_and_analyse(wav, full)
        target, style_info = _style_target(parts, analysis)

    info = SR.repair(wav, None, out, engine=engine, mode="offset", text_parts=parts,
                     strength=strength, max_shift_st=max_shift_st, target_override=target,
                     curve=curve, tau_st=tau_st, deadzone_st=deadzone_st)
    info = dict(info)
    info.update({"engine": engine, "strength": strength, "max_shift_st": max_shift_st,
                 "curve": curve, "tau_st": tau_st, "deadzone_st": deadzone_st,
                 "style": style_info, "out": os.path.abspath(out)})
    if verbose:
        print(f"[accent_api] {os.path.basename(wav)}: r {info.get('r_before'):+.3f} -> "
              f"{info.get('r_after'):+.3f}, {info.get('final_dur_s')} s")
    return info


def repair_array(audio, sr, text=None, *, text_parts=None, **kwargs):
    """Same as repair_file, but takes a numpy float array and returns the repaired array.

    Returns (audio_out, sr_out, info).
    """
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    with tempfile.TemporaryDirectory(prefix="accent_api_") as td:
        src = os.path.join(td, "in.wav")
        dst = os.path.join(td, "out.wav")
        sf.write(src, audio, int(sr))
        info = repair_file(src, text, dst, text_parts=text_parts, **kwargs)
        y, sr_out = sf.read(dst, dtype="float32")
    return y, sr_out, info


def analyze_file(wav, text=None, top_k=3):
    """Timbre profile + prosody style vector + Top-k JVS narrators (no modification)."""
    if not text:
        raise ValueError("text is required for analysis (alignment is text-driven)")
    return match_speakers(wav, text, top_k=top_k)


# --------------------------------------------------------------------------- CLI
def _cmd_repair(a):
    info = repair_file(a.wav, a.text, a.out, engine=a.engine, strength=a.strength,
                       max_shift_st=a.max_shift_st, style=not a.no_style,
                       curve=a.curve, tau_st=a.tau_st, deadzone_st=a.deadzone_st,
                       verbose=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(info, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: info.get(k) for k in
                      ("r_before", "r_after", "base_hz_before", "target_median_hz",
                       "final_dur_s", "engine", "strength", "max_shift_st", "out")},
                     ensure_ascii=False, indent=2))
    if info.get("style"):
        print(f"style match: {info['style']['matched']} "
              f"(cos {info['style']['cosine']:+.3f}, scale x{info['style']['scale']:.2f})")


def _cmd_analyze(a):
    res = analyze_file(a.wav, a.text, top_k=a.top_k)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("repair", help="repair a recording's pitch accent")
    r.add_argument("--wav", required=True)
    r.add_argument("--text", default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--engine", choices=["world", "psola", "bigvgan"], default=DEFAULT_ENGINE)
    r.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    r.add_argument("--max-shift-st", type=float, default=DEFAULT_MAX_SHIFT_ST)
    r.add_argument("--curve", choices=["linear", "log"], default="linear")
    r.add_argument("--tau-st", type=float, default=1.0)
    r.add_argument("--deadzone-st", type=float, default=0.0)
    r.add_argument("--no-style", action="store_true",
                   help="do not rescale the target contour to the closest JVS narrator")
    r.add_argument("--json", default=None, help="write the full result dict here")
    r.set_defaults(func=_cmd_repair)

    a = sub.add_parser("analyze", help="speaker profile + closest JVS narrators")
    a.add_argument("--wav", required=True)
    a.add_argument("--text", required=True)
    a.add_argument("--top-k", type=int, default=3)
    a.set_defaults(func=_cmd_analyze)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
