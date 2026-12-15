#!/usr/bin/env python3
"""Phase 2 final pipeline (orchestrator).

Per utterance it decides where the CONTENT comes from, then renders:

  native  : the JVS reference rendition is the content source (correct morae,
            correct timing). Handles mispronunciations, which cannot be fixed by
            pitch/time warping. Rendered by bridge_batch with no further prosody work.
  learner : the learner's own audio is the content source (their performance is kept),
            then rubberband post-stretch to the predicted duration and the F0
            shape-transfer layer are applied.

Both paths end with Seed-VC V2 (convert_style=False) using the learner's own
recording as the timbre reference, so the output is always the learner's voice.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

AC = "/mnt/d/自研模型/accent-conversion"
D16 = os.path.join(AC, "my_shadowing_16k")
JVS1 = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from phase2_mora import detect  # noqa: E402


def run(cmd):
    print("  $", " ".join(cmd[-8:]))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["native", "learner", "hybrid"], default="native")
    ap.add_argument("--cer-threshold", type=float, default=0.15)
    ap.add_argument("--out", default=os.path.join(AC, "baseline_outputs", "final"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--intelligibility-cfg-rate", type=float, default=0.9,
                    help="higher = keeps consonant detail (fixes gyo->nyo style blur), "
                         "recommended 0.9")
    ap.add_argument("--diffusion-steps", type=int, default=25)
    args = ap.parse_args()

    texts = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))
    timings = json.load(open(os.path.join(D16, "word_timings.json"), encoding="utf-8"))
    mapping = {m["decoded"]: m for m in
               json.load(open(os.path.join(D16, "mapping.json"), encoding="utf-8"))}
    align = {p["file"]: p for p in
             json.load(open(os.path.join(D16, "alignment.json"), encoding="utf-8"))["pairs"]}

    os.makedirs(args.out, exist_ok=True)
    plan, native_files, learner_files = [], [], []
    print(f"=== plan (policy={args.policy}) ===")
    for name in sorted(texts):
        _, errors, tgt, act = detect(texts[name], timings[name]["words"])
        src_cer = align.get(name, {}).get("cer_diag")
        gt = mapping.get(name, {}).get("gt_utt_id", "")
        native = os.path.join(JVS1, gt.rsplit("parallel100_", 1)[-1] + ".wav")
        has_native = os.path.exists(native)
        if args.policy == "native":
            use_native = has_native
        elif args.policy == "learner":
            use_native = False
        else:
            use_native = has_native and src_cer is not None and src_cer > args.cer_threshold
        rec = {"file": name, "source_cer": src_cer, "mora_errors": errors,
               "n_mora_errors": len(errors), "content": "native" if use_native else "learner"}
        plan.append(rec)
        (native_files if use_native else learner_files).append(name)
        print(f"  {name:10} srcCER={src_cer:.3f}  mora_err={len(errors):2d}  -> {rec['content']}")

    # ---- path A: native content (no extra prosody work needed)
    if native_files:
        print(f"\n=== render native content ({len(native_files)}) ===")
        native_src = os.path.join(args.out, "_native_src")
        os.makedirs(native_src, exist_ok=True)
        for rec in plan:
            if rec["content"] != "native":
                continue
            gt = mapping.get(rec["file"], {}).get("gt_utt_id", "")
            src = os.path.join(JVS1, gt.rsplit("parallel100_", 1)[-1] + ".wav")
            shutil.copyfile(src, os.path.join(native_src, rec["file"]))
        run([sys.executable, os.path.join(SCRIPTS, "bridge_batch.py"),
             "--stretch-stage", "none", "--similarity-cfg-rate", "0.7",
             "--intelligibility-cfg-rate", str(args.intelligibility_cfg_rate),
             "--diffusion-steps", str(args.diffusion_steps),
             "--content-dir", native_src,
             "--seed", str(args.seed), "--only", *native_files,
             "--out", os.path.join(args.out, "_native")])

    # ---- path B: learner content -> VC, then rubberband stretch, then F0 shape transfer
    if learner_files:
        print(f"\n=== render learner content ({len(learner_files)}) ===")
        run([sys.executable, os.path.join(SCRIPTS, "bridge_batch.py"),
             "--stretch-stage", "post", "--stretcher", "rubberband",
             "--similarity-cfg-rate", "0.7",
             "--intelligibility-cfg-rate", str(args.intelligibility_cfg_rate),
             "--diffusion-steps", str(args.diffusion_steps),
             "--seed", str(args.seed),
             "--only", *learner_files, "--out", os.path.join(args.out, "_learner_vc")])
        run([sys.executable, os.path.join(SCRIPTS, "pitch_transfer_v2.py"),
             "--f0-base", "observed", "--alpha", "0.7", "--contour-smooth",
             "--range-scale", "1", "--conv-dir", os.path.join(args.out, "_learner_vc"),
             "--out", os.path.join(args.out, "_learner_f0")])

    # ---- merge
    print("\n=== merge ===")
    for rec in plan:
        if rec["content"] == "native":
            src = os.path.join(args.out, "_native", f"conv_{rec['file']}")
        else:
            src = os.path.join(args.out, "_learner_f0", f"conv_{rec['file']}")
        dst = os.path.join(args.out, f"conv_{rec['file']}")
        if os.path.exists(src):
            shutil.copyfile(src, dst)
            print(f"  {rec['file']} <- {os.path.basename(os.path.dirname(src))}")
        else:
            print(f"  [missing] {rec['file']}")

    json.dump(plan, open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nout ->", args.out)


if __name__ == "__main__":
    main()
