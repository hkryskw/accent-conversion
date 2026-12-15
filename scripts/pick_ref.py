#!/usr/bin/env python3
"""Pick a deterministic reference utterance for a JVS speaker from the manifest."""
import argparse
import json

MANIFEST = "/mnt/d/自研模型/accent-conversion/clean_jvs/manifest.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spk", default="jvs031")
    ap.add_argument("--subset", default="parallel100")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--manifest", default=MANIFEST)
    args = ap.parse_args()

    recs = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["spk_id"] == args.spk and r["subset"] == args.subset:
                recs.append(r)
    recs.sort(key=lambda r: r["utt_id"])
    start = args.index
    for r in recs[start:start + args.limit]:
        print(f"{r['utt_id']}\t{r['wav_path']}\t{r['text'][:30]}")


if __name__ == "__main__":
    main()
