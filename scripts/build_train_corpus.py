#!/usr/bin/env python3
"""Materialize a fine-tuning corpus for Seed-VC V2.

Seed-VC fine-tuning consumes *target-speaker* audio only (no (source,target) pairs),
so paired_train/ holds the chosen native JVS speaker's 130 utterances, copied and
verified to the 1-30 s window required by data/ft_dataset.py.

Idempotent: skips files already present with matching size.
"""
import argparse
import json
import os
import shutil

MANIFEST = "/mnt/d/自研模型/accent-conversion/clean_jvs/manifest.jsonl"
OUT_ROOT = "/mnt/d/自研模型/accent-conversion/paired_train"
MIN_SEC, MAX_SEC = 1.0, 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spk", default="jvs031")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out-root", default=OUT_ROOT)
    args = ap.parse_args()

    import soundfile as sf

    dest = os.path.join(args.out_root, f"{args.spk}_native")
    os.makedirs(dest, exist_ok=True)

    recs = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["spk_id"] == args.spk:
                recs.append(r)
    recs.sort(key=lambda r: r["utt_id"])

    copied, skipped, rejected = 0, 0, []
    total_sec = 0.0
    index = []
    for r in recs:
        src = r["wav_path"]
        info = sf.info(src)
        if not (MIN_SEC <= info.duration <= MAX_SEC):
            rejected.append((r["utt_id"], round(info.duration, 2)))
            continue
        dst = os.path.join(dest, os.path.basename(src))
        if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
            shutil.copy2(src, dst)
            copied += 1
        else:
            skipped += 1
        total_sec += info.duration
        index.append({
            "utt_id": r["utt_id"],
            "file": os.path.basename(dst),
            "duration": round(info.duration, 3),
            "sr": info.samplerate,
            "subset": r["subset"],
            "text": r["text"],
        })

    meta = {
        "speaker": args.spk,
        "gender": recs[0]["gender"] if recs else None,
        "n_utterances": len(index),
        "total_seconds": round(total_sec, 1),
        "copied": copied,
        "skipped_existing": skipped,
        "rejected_out_of_window": rejected,
        "dir": dest,
        "items": index,
    }
    with open(os.path.join(args.out_root, "corpus_info.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"speaker={args.spk} utts={len(index)} total={total_sec/60:.1f} min "
          f"copied={copied} skipped={skipped} rejected={len(rejected)}")
    print("dir:", dest)


if __name__ == "__main__":
    main()
