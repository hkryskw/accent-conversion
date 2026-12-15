#!/usr/bin/env python3
"""Phase 2: filter JVS (parallel100 + nonpara30 only) and build manifest.jsonl.

Idempotent: re-running rewrites the manifest deterministically.
Excludes falset10 (falsetto) and whisper10 (whispered) subsets entirely.
"""
import argparse
import json
import os
import sys
import zipfile

CANDIDATE_ROOTS = [
    "/mnt/d/自研模型/accent-conversion/raw_jvs/jvs_ver1",
    "/mnt/d/自研模型/accent-conversion/raw_jvs/jvs_ver1/jvs_ver1",
    "/mnt/d/自研模型/jvs_ver1/jvs_ver1",
    "/mnt/d/自研模型/jvs_ver1",
    "/mnt/d/jvs_ver1/jvs_ver1",
]
ZIP_PATH = "/mnt/d/自研模型/accent-conversion/raw_jvs/jvs_ver1.zip"
OUT = "/mnt/d/自研模型/accent-conversion/clean_jvs/manifest.jsonl"
SUBSETS = ("parallel100", "nonpara30")
SPEAKERS = [f"jvs{i:03d}" for i in range(1, 101)]


def log(msg):
    print(msg, flush=True)


def find_root(explicit=None):
    if explicit:
        return explicit if os.path.isdir(explicit) else None
    for c in CANDIDATE_ROOTS:
        if os.path.isdir(os.path.join(c, "jvs001")):
            return c
    return None


def unzip_if_needed():
    if not os.path.exists(ZIP_PATH):
        return None
    target = "/mnt/d/自研模型/accent-conversion/raw_jvs/jvs_ver1"
    log(f"[unzip] {ZIP_PATH} -> {target}")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall("/mnt/d/自研模型/accent-conversion/raw_jvs")
    return find_root(target)


def parse_gender(root):
    path = os.path.join(root, "gender_f0range.txt")
    table = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.split()
            if i == 0 or len(parts) < 4:
                continue
            spk, gender, f0min, f0max = parts[0], parts[1], parts[2], parts[3]
            table[spk] = {"gender": gender, "f0_min": float(f0min), "f0_max": float(f0max)}
    return table


def parse_transcripts(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if ":" in line:
                uid, text = line.split(":", 1)
                out[uid.strip()] = text.strip()
            else:
                out[line.strip()] = ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jvs-root", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--verify-expected", type=int, default=13000)
    ap.add_argument("--exclude-speakers", default="",
                    help="comma-separated speaker ids to drop (e.g. jvs030,jvs074,jvs089)")
    args = ap.parse_args()
    excluded = {s.strip() for s in args.exclude_speakers.split(",") if s.strip()}

    root = find_root(args.jvs_root)
    if root is None:
        root = unzip_if_needed()
    if root is None:
        log("JVS_ROOT_NOT_FOUND")
        log("Place jvs_ver1.zip in accent-conversion/raw_jvs/ or extract jvs_ver1 there.")
        return 3
    log(f"[root] {root}")

    gender = parse_gender(root)
    log(f"[gender_table] {len(gender)} speakers "
        f"(M={sum(1 for v in gender.values() if v['gender']=='M')}, "
        f"F={sum(1 for v in gender.values() if v['gender']=='F')})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = 0
    missing_speakers = []
    missing_wavs = []
    per_speaker = {}
    tmp_out = args.out + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as fo:
        for spk in SPEAKERS:
            if spk in excluded:
                per_speaker[spk] = 0
                continue
            spk_dir = os.path.join(root, spk)
            if not os.path.isdir(spk_dir):
                missing_speakers.append(spk)
                continue
            if spk not in gender:
                log(f"[warn] {spk} missing from gender_f0range.txt")
            g = gender.get(spk, {}).get("gender", "U")
            cnt = 0
            for subset in SUBSETS:
                sub_dir = os.path.join(spk_dir, subset)
                trans = parse_transcripts(os.path.join(sub_dir, "transcripts_utf8.txt"))
                wav_dir = os.path.join(sub_dir, "wav24kHz16bit")
                if not trans:
                    log(f"[warn] {spk}/{subset} no transcripts")
                    continue
                for uid, text in trans.items():
                    wav = os.path.join(wav_dir, uid + ".wav")
                    if not os.path.exists(wav):
                        missing_wavs.append(f"{spk}/{subset}/{uid}")
                        continue
                    rec = {
                        "utt_id": f"{spk}_{subset}_{uid}",
                        "spk_id": spk,
                        "gender": g,
                        "subset": subset,
                        "wav_path": wav,
                        "text": text,
                        "f0_min": gender.get(spk, {}).get("f0_min"),
                        "f0_max": gender.get(spk, {}).get("f0_max"),
                    }
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
                    cnt += 1
            per_speaker[spk] = cnt
    os.replace(tmp_out, args.out)

    log(f"[manifest] {args.out} lines={n}")
    log(f"[manifest] speakers={len(per_speaker)} missing_speaker_dirs={missing_speakers}")
    if missing_wavs:
        log(f"[manifest] missing_wavs={len(missing_wavs)} sample={missing_wavs[:5]}")
    bad = {k: v for k, v in per_speaker.items() if v != 130}
    if bad:
        log(f"[manifest] speakers_without_130_utts={bad}")

    # candidate reference speakers by gender, sorted by stable F0 range
    log("\n=== Candidate reference speakers ===")
    for g in ("M", "F"):
        rows = [(s, v["f0_min"], v["f0_max"], per_speaker.get(s, 0))
                for s, v in gender.items() if v["gender"] == g]
        rows.sort(key=lambda r: (r[1], r[2]))
        log(f"[{g}] count={len(rows)}")
        for s, lo, hi, c in rows:
            log(f"  {s} F0={lo:.0f}-{hi:.0f}Hz utts={c}")

    log("\n=== Assertions ===")
    log(f"line_count={n} expected={args.verify_expected} -> {'PASS' if n == args.verify_expected else 'MISMATCH'}")
    with open(args.out, encoding="utf-8") as f:
        joined = f.read()
    bad_tokens = [t for t in ("falset10", "falsetto10", "whisper10") if t in joined]
    log(f"forbidden_tokens={bad_tokens} -> {'PASS' if not bad_tokens else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
