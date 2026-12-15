#!/usr/bin/env python3
"""CER + duration metrics for an existing directory of converted wavs (no inference).

Used for post-processing experiments (e.g. tempo normalisation) where re-running
the VC model would be wasteful.
"""
import argparse
import json
import os
import subprocess
import unicodedata

import jiwer
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
ASR_PY = "/root/mlenv/bin/python"


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in text
                   if not unicodedata.category(ch)[0] in "PS" and not ch.isspace())


def cer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 1.0
    return 0.0 if not h else float(jiwer.cer(r, h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True)
    ap.add_argument("--transcripts", default=os.path.join(AC, "my_shadowing_16k", "transcripts.json"))
    ap.add_argument("--native-dir", default="/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.transcripts, encoding="utf-8") as f:
        trans = json.load(f)
    # "s01.wav" -> native same-sentence wav, via the take<->utterance mapping
    nat_map = {}
    mp = os.path.join(AC, "my_shadowing_16k", "mapping.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            for m in json.load(f):
                gt = m["gt_utt_id"] or ""
                nat_map[m["decoded"]] = gt.rsplit("parallel100_", 1)[-1] + ".wav" if gt else None
    wavs = sorted(os.path.join(args.conv_dir, n) for n in os.listdir(args.conv_dir)
                  if n.startswith("conv_") and n.endswith(".wav"))
    if not wavs:
        raise SystemExit("no conv_*.wav found")

    asr_json = os.path.join(args.conv_dir, "asr_ceronly.json")
    proc = subprocess.run([ASR_PY, os.path.join(AC, "scripts", "ac_asr.py"), asr_json] + wavs,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-1500:])
        raise SystemExit("ASR failed")
    with open(asr_json, encoding="utf-8") as f:
        hyp = {os.path.basename(r["path"]): r["text"] for r in json.load(f)}

    rows = []
    for w in wavs:
        base = os.path.basename(w)
        key = base.replace("conv_", "", 1)
        gt = trans.get(key, "")
        y, sr = sf.read(w)
        native = os.path.join(args.native_dir, nat_map.get(key) or "")
        nat_dur = sf.info(native).duration if nat_map.get(key) and os.path.exists(native) else None
        dur = len(y) / sr
        rows.append({
            "file": key,
            "cer": round(cer(gt, hyp.get(base, "")), 4),
            "dur": round(dur, 3),
            "dur_native": round(nat_dur, 3) if nat_dur else None,
            "dur_ratio": round(dur / nat_dur, 3) if nat_dur else None,
            "asr": hyp.get(base, ""),
        })

    mean_cer = sum(r["cer"] for r in rows) / len(rows)
    ratios = [r["dur_ratio"] for r in rows if r["dur_ratio"]]
    print(f"{'file':10}{'CER':>8}{'dur':>8}{'dur_nat':>9}{'ratio':>8}")
    for r in rows:
        print(f"{r['file']:10}{r['cer']:>8.3f}{r['dur']:>8.2f}"
              f"{(r['dur_native'] or 0):>9.2f}{(r['dur_ratio'] or 0):>8.3f}")
    print(f"\nmean CER = {mean_cer:.4f}   mean dur_ratio_vs_native = {sum(ratios)/len(ratios):.3f}")

    out = args.out or os.path.join(args.conv_dir, "cer_metrics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"conv_dir": args.conv_dir, "mean_cer": round(mean_cer, 4),
                   "mean_dur_ratio_vs_native": round(sum(ratios) / len(ratios), 4),
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print("written ->", out)


if __name__ == "__main__":
    main()
