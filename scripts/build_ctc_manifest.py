#!/usr/bin/env python3
"""P1-a: build the phone-CTC training manifest from JVS labels.

For every usable utterance we need (wav, phoneme sequence). The monophone labels give
the sequence; CTC learns the alignment itself, so we do not need frame boundaries here.

Writes dataset/ctc/manifest.jsonl and vocab.json.
"""
import glob
import json
import os

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
AC = "/mnt/d/自研模型/accent-conversion"
OUT = os.path.join(AC, "dataset", "ctc")
SUBSETS = ("parallel100", "nonpara30")
SPEAKERS = [f"jvs{i:03d}" for i in range(1, 101)]
EXCLUDE = {"jvs006", "jvs028", "jvs030", "jvs074", "jvs089"}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    vocab = set()
    for spk in SPEAKERS:
        if spk in EXCLUDE:
            continue
        for subset in SUBSETS:
            lab_dir = os.path.join(ROOT, spk, subset, "lab", "mon")
            wav_dir = os.path.join(ROOT, spk, subset, "wav24kHz16bit")
            if not os.path.isdir(lab_dir):
                continue
            for lab in sorted(glob.glob(os.path.join(lab_dir, "*.lab"))):
                utt = os.path.basename(lab)[:-4]
                wav = os.path.join(wav_dir, utt + ".wav")
                if not os.path.exists(wav):
                    continue
                phones = []
                with open(lab, encoding="utf-8") as f:
                    for line in f:
                        a = line.split()
                        if len(a) >= 3:
                            phones.append(a[2])
                if not phones:
                    continue
                vocab.update(phones)
                rows.append({"utt_id": f"{spk}_{subset}_{utt}", "wav": wav,
                             "phones": phones})
    vocab = sorted(vocab)
    with open(os.path.join(OUT, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"phones": vocab}, open(os.path.join(OUT, "vocab.json"), "w",
                                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"utterances={len(rows)}  phones={len(vocab)}: {' '.join(vocab)}")
    total = sum(len(r["phones"]) for r in rows)
    print(f"total phone tokens={total}")


if __name__ == "__main__":
    main()
