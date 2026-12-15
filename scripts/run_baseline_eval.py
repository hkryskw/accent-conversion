#!/usr/bin/env python3
"""Phase 3: Seed-VC V2 accent-conversion baseline / fine-tuned evaluation.

Runs inside /root/ac-env. Three stages, matching the dual-environment requirement:

  1. Inference (ac-env):    V2 zero-shot or fine-tuned conversion, source -> native ref
  2. ASR CER  (mlenv):      /root/mlenv/bin/python ac_asr.py  (faster-whisper-large-v3)
  3. F0       (ac-env):     praat-parselmouth contours, correlations, duration ratio

Writes one JSON report + prints a table. Never runs while train_v2.py is alive
(VRAM guardrail).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import unicodedata

AC_ROOT = "/mnt/d/自研模型/accent-conversion"
SEEDVC = "/mnt/d/自研模型/seed-vc"
ASR_PY = "/root/mlenv/bin/python"
ASR_SCRIPT = os.path.join(AC_ROOT, "scripts", "ac_asr.py")
MANIFEST = os.path.join(AC_ROOT, "clean_jvs", "manifest.jsonl")
DEFAULT_SOURCES = "/mnt/d/自研模型/test-audio-mono"
SHADOWING = os.path.join(AC_ROOT, "my_shadowing")

SRC_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".opus", ".ogg")


# ---------------------------------------------------------------- guardrails
def assert_training_not_running():
    try:
        out = subprocess.run(["pgrep", "-af", "train_v2.py"], capture_output=True, text=True)
        if out.returncode == 0 and "train_v2.py" in out.stdout:
            sys.exit("[GUARD] train_v2.py is running; refusing to use the GPU concurrently "
                     "(VRAM guardrail). Wait for training to finish.")
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------- text utils
def normalize_ja(text):
    text = unicodedata.normalize("NFKC", text or "")
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S") or ch.isspace():
            continue
        out.append(ch)
    return "".join(out)


def cer(ref, hyp):
    import jiwer
    ref_n, hyp_n = normalize_ja(ref), normalize_ja(hyp)
    if not ref_n:
        return None
    if not hyp_n:
        return 1.0
    return float(jiwer.cer(ref_n, hyp_n))


# ---------------------------------------------------------------- F0 analysis
def f0_contour(path):
    import numpy as np
    import parselmouth
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch(pitch_floor=60, pitch_ceiling=500, time_step=0.01)
    f0 = pitch.selected_array["frequency"].astype(float)
    return f0, float(len(y) / sr)


def f0_summary(f0):
    import numpy as np
    v = f0[f0 > 0]
    if v.size < 5:
        return {"mean": None, "p10": None, "p90": None, "voiced_ratio": 0.0}
    return {
        "mean": float(np.mean(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
        "voiced_ratio": float(v.size / f0.size),
    }


def contour_corr(f0a, f0b, n=100):
    """Time-normalized Pearson r over voiced frames of both contours."""
    import numpy as np
    va = f0a[f0a > 0]
    vb = f0b[f0b > 0]
    if va.size < 10 or vb.size < 10:
        return None
    ga = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, va.size), va)
    gb = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, vb.size), vb)
    if ga.std() < 1e-6 or gb.std() < 1e-6:
        return None
    return float(np.corrcoef(ga, gb)[0, 1])


# ---------------------------------------------------------------- reference
def pick_ref(spk, manifest=MANIFEST):
    recs = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["spk_id"] == spk and r["subset"] == "parallel100":
                recs.append(r)
    recs.sort(key=lambda r: r["utt_id"])
    if not recs:
        raise SystemExit(f"no reference utterances for {spk}")
    return recs[0]


def make_ref_from_wav(wav_path):
    """Build a ref record for an explicit reference wav and look up its transcript
    (parallel100/wav24kHz16bit/X.wav -> parallel100/transcripts_utf8.txt)."""
    utt = os.path.basename(wav_path).rsplit(".", 1)[0]
    text = ""
    trans = os.path.join(os.path.dirname(os.path.dirname(wav_path)), "transcripts_utf8.txt")
    if os.path.exists(trans):
        with open(trans, encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    uid, t = line.split(":", 1)
                    if uid.strip() == utt:
                        text = t.strip()
                        break
    return {"utt_id": utt, "wav_path": wav_path, "text": text}


# ---------------------------------------------------------------- inference
def convert_all(sources, ref_wav, out_dir, cfm_ckpt, args):
    """One model load, many conversions (inference_v2 caches the wrapper globally)."""
    os.makedirs(out_dir, exist_ok=True)
    here = os.getcwd()
    sys.path.insert(0, SEEDVC)
    os.chdir(SEEDVC)
    import inference_v2 as iv2
    import argparse as ap

    ns = ap.Namespace(
        diffusion_steps=args.diffusion_steps,
        length_adjust=args.length_adjust,
        intelligibility_cfg_rate=args.intelligibility_cfg_rate,
        similarity_cfg_rate=args.similarity_cfg_rate,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        convert_style=args.convert_style,
        anonymization_only=False,
        compile=False,
        cfm_checkpoint_path=cfm_ckpt,
        ar_checkpoint_path=args.ar_ckpt,
    )

    results = []
    import torch
    for i, src in enumerate(sources):
        # V2 decoding samples (top-p / temperature); fix the seed per utterance so
        # baseline vs fine-tuned comparisons are not dominated by sampling noise.
        torch.manual_seed(args.seed + i)
        audio = iv2.convert_voice_v2(src, ref_wav, ns)
        if audio is None:
            results.append((src, None))
            continue
        sr, wav = audio
        import soundfile as sf
        out = os.path.join(out_dir, f"conv_{os.path.basename(src).rsplit('.', 1)[0]}.wav")
        sf.write(out, wav, sr)
        results.append((src, out))
    os.chdir(here)
    return results


# ---------------------------------------------------------------- ASR stage
def run_asr(paths, out_json):
    cmd = [ASR_PY, ASR_SCRIPT, out_json] + paths
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ASR failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    with open(out_json, encoding="utf-8") as f:
        rows = json.load(f)
    return {os.path.abspath(r["path"]): r["text"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--ref-spk", default="jvs031")
    ap.add_argument("--ref-utt-wav", default=None,
                    help="explicit reference wav (overrides --ref-spk)")
    ap.add_argument("--sources-dir", default=None)
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--cfm-ckpt", default=None, help="fine-tuned CFM checkpoint (.pth)")
    ap.add_argument("--ar-ckpt", default=None)
    ap.add_argument("--convert-style", action=argparse.BooleanOptionalAction, default=True,
                    help="V2 AR style/accent conversion (--no-convert-style = timbre only)")
    ap.add_argument("--diffusion-steps", type=int, default=25)
    ap.add_argument("--length-adjust", type=float, default=1.0,
                    help="output tempo factor; <1 speeds the speech up (tempo normalisation)")
    ap.add_argument("--intelligibility-cfg-rate", type=float, default=0.7)
    ap.add_argument("--similarity-cfg-rate", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--transcripts", default=None, help="JSON {basename: ground-truth text}")
    ap.add_argument("--seed", type=int, default=1234,
                    help="base RNG seed; each utterance uses seed+i for reproducible sampling")
    ap.add_argument("--skip-asr", action="store_true")
    args = ap.parse_args()

    assert_training_not_running()

    # ---- sources
    if args.sources:
        sources = args.sources
        src_origin = "explicit"
    else:
        d = args.sources_dir or (SHADOWING if os.path.isdir(SHADOWING) and
                                 any(f.lower().endswith(SRC_EXTS) for f in os.listdir(SHADOWING))
                                 else DEFAULT_SOURCES)
        sources = sorted(p for p in glob.glob(os.path.join(d, "*"))
                         if p.lower().endswith(SRC_EXTS))
        src_origin = d
    if not sources:
        sys.exit("no source audio found")
    print(f"[sources] {len(sources)} files from {src_origin}")

    gt_map = {}
    if args.transcripts and os.path.exists(args.transcripts):
        with open(args.transcripts, encoding="utf-8") as f:
            gt_map = {os.path.basename(k): v for k, v in json.load(f).items()}

    ref = make_ref_from_wav(args.ref_utt_wav) if args.ref_utt_wav else pick_ref(args.ref_spk)
    print(f"[ref] {ref['utt_id']} {ref['wav_path']}")

    out_dir = os.path.join(AC_ROOT, "baseline_outputs", args.tag)
    print(f"[infer] model={'finetuned' if args.cfm_ckpt else 'zero-shot-v2'} -> {out_dir}")
    pairs = convert_all(sources, ref["wav_path"], out_dir, args.cfm_ckpt, args)
    pairs = [(s, o) for s, o in pairs if o]
    if not pairs:
        sys.exit("all conversions failed")
    print(f"[infer] {len(pairs)} conversions done")

    # ---- ASR (mlenv)
    asr = {}
    if not args.skip_asr:
        asr_json = os.path.join(out_dir, "asr_raw.json")
        asr_paths = sorted({os.path.abspath(p) for _, o in pairs for p in (o,)} |
                           {os.path.abspath(s) for s, _ in pairs} |
                           {os.path.abspath(ref["wav_path"])})
        print(f"[asr] {len(asr_paths)} files in mlenv (faster-whisper-large-v3)")
        asr = run_asr(asr_paths, asr_json)

    # ---- per-utterance metrics
    ref_f0, ref_dur = f0_contour(ref["wav_path"])
    ref_stats = f0_summary(ref_f0)
    ref_text = gt_map.get(os.path.basename(ref["wav_path"]), ref.get("text", ""))

    rows = []
    for src, conv in pairs:
        src_f0, src_dur = f0_contour(src)
        conv_f0, conv_dur = f0_contour(conv)
        src_asr = asr.get(os.path.abspath(src), "")
        conv_asr = asr.get(os.path.abspath(conv), "")
        base = os.path.basename(src)
        gt = gt_map.get(base) or (ref_text if base == os.path.basename(ref["wav_path"]) else "")
        pseudo_gt = src_asr if not gt else gt
        rows.append({
            "source": src,
            "converted": conv,
            "gt_source": gt or None,
            "gt_used": "manual" if gt else "asr_of_source(pseudo)",
            "asr_source": src_asr,
            "asr_converted": conv_asr,
            "cer_converted_vs_gt": (cer(pseudo_gt, conv_asr) if asr else None),
            "cer_source_vs_gt": (cer(pseudo_gt, src_asr) if asr else None),
            "f0_source": f0_summary(src_f0),
            "f0_converted": f0_summary(conv_f0),
            "f0_reference": ref_stats,
            "f0_corr_source_converted": contour_corr(src_f0, conv_f0),
            "f0_corr_converted_reference": contour_corr(conv_f0, ref_f0),
            "dur_source": round(src_dur, 3),
            "dur_converted": round(conv_dur, 3),
            "duration_ratio": round(conv_dur / src_dur, 3) if src_dur else None,
        })

    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "tag": args.tag,
        "model": "fine-tuned V2 CFM" if args.cfm_ckpt else "zero-shot Seed-VC V2 (cfm_small+ar_base)",
        "cfm_ckpt": args.cfm_ckpt,
        "convert_style": args.convert_style,
        "ref_speaker": args.ref_spk,
        "ref_utt": ref["utt_id"],
        "ref_text": ref_text,
        "ref_asr": asr.get(os.path.abspath(ref["wav_path"]), ""),
        "ref_cer_asr_floor": (cer(ref_text, asr.get(os.path.abspath(ref["wav_path"]), ""))
                              if asr else None),
        "sources_origin": src_origin,
        "n_utterances": len(rows),
        "mean_cer_converted": avg("cer_converted_vs_gt"),
        "mean_cer_source": avg("cer_source_vs_gt"),
        "mean_f0_corr_src_conv": avg("f0_corr_source_converted"),
        "mean_f0_corr_conv_ref": avg("f0_corr_converted_reference"),
        "mean_duration_ratio": avg("duration_ratio"),
        "f0_reference": ref_stats,
        "mean_f0_source": round(sum(r["f0_source"]["mean"] for r in rows if r["f0_source"]["mean"]) /
                                max(1, len([r for r in rows if r["f0_source"]["mean"]]))), 
        "mean_f0_converted": round(sum(r["f0_converted"]["mean"] for r in rows if r["f0_converted"]["mean"]) /
                                  max(1, len([r for r in rows if r["f0_converted"]["mean"]]))) if any(r["f0_converted"]["mean"] for r in rows) else None,
        "pseudo_gt_warning": (None if gt_map else
                              "No manual transcripts supplied: CER is measured against "
                              "ASR(source), i.e. a content-preservation proxy, not true accuracy."),
        "utterances": rows,
    }

    report = os.path.join(AC_ROOT, "baseline_outputs", f"eval_report_{args.tag}.json")
    with open(report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    for k in ("tag", "model", "ref_speaker", "n_utterances", "mean_cer_source",
              "mean_cer_converted", "mean_f0_corr_src_conv", "mean_f0_corr_conv_ref",
              "mean_duration_ratio", "ref_cer_asr_floor"):
        print(f"{k:28} {summary[k]}")
    print("\n=== PER UTTERANCE ===")
    for r in rows:
        print(f"{os.path.basename(r['source']):24} CER {r['cer_source_vs_gt']} -> "
              f"{r['cer_converted_vs_gt']}  F0corr {r['f0_corr_source_converted']}  "
              f"dur x{r['duration_ratio']}")
    print(f"\nreport -> {report}")


if __name__ == "__main__":
    main()
