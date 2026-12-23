#!/usr/bin/env python3
"""Can the standard be a real native recording? Test on learner s10 (JVS VOICEACTRESS100_010).

- learner: my_shadowing_16k/s10.wav (user's reading of the sentence)
- target A: jvs001's actual recording of the same sentence (per-mora contour, mean-centred)
- target B: the 98-speaker native median template
- target C: the BiGRU predicted contour (current default)
- criterion: HELD-OUT native references not used to build the targets
    * jvs058's actual recording
    * the 98-speaker native median template (only for A/C)
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

TEXT = "スマートフォンから、フィーチャーフォンまで、マルチデバイスに対応。"
KEY = "VOICEACTRESS100_010"
LEARNER = os.path.join(AC, "my_shadowing_16k/s10.wav")
OUTDIR = os.path.join(AC, "samples/native_ref_demo")
os.makedirs(OUTDIR, exist_ok=True)


def native_contour(spk):
    base = f"/mnt/d/自研模型/jvs_ver1/jvs_ver1/{spk}/parallel100"
    wav = os.path.join(base, "wav24kHz16bit", f"{KEY}.wav")
    lab = os.path.join(base, "lab", "mon", f"{KEY}.lab")
    groups = jp.group_morae(jp.read_mon(lab))
    st = jp.mora_f0_st(wav, groups)
    return st, groups


prep = jp.prepare_learner_audio(LEARNER)
spans, score = SR.align(prep, TEXT, SR.CKPT)
groups_l = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                           if s["start"] is not None])
learner_st = jp.mora_f0_st(prep, groups_l)
print("learner morae:", len(groups_l), " ctc", round(score, 1))

nat1, g1 = native_contour("jvs001")
nat58, g58 = native_contour("jvs058")
tmpl = np.load(os.path.join(AC, "dataset/jvs_sentence_std_100.npz"),
               allow_pickle=True)[KEY]
print("mora counts: learner", len(groups_l), " jvs001", len(nat1),
      " jvs058", len(nat58), " template", len(tmpl))


def centre(x):
    x = np.asarray(x, float)
    return x - np.nanmedian(x)


def r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 else float("nan")


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.sum() else float("nan")


targets = {
    "native_jvs001": centre(nat1),
    "template98": centre(tmpl),
    "bigru": centre(predict_sentence_contour(TEXT)),
}
if len(nat1) != len(groups_l) or len(tmpl) != len(groups_l):
    raise SystemExit("length mismatch, cannot run")

outs = {"raw": None}
for name, tgt in targets.items():
    out = os.path.join(OUTDIR, f"s10_to_{name}.wav")
    info = SR.repair(LEARNER, None, out, engine="world", mode="offset",
                     text_parts=[TEXT], strength=0.6, max_shift_st=2.5,
                     target_override=np.asarray(tgt))
    outs[name] = out
    print(f"  {name:14} r_before {info['r_before']:+.3f}  r_after {info['r_after']:+.3f} "
          f" dur {info['final_dur_s']}")

# evaluate all outputs against held-out references
print("\nEvaluation: r / RMSE (st) against held-out native references")
print(f"  {'version':14} | {'vs jvs058 (unseen native)':>28} | {'vs template98 (median)':>24}")
for name, path in [("raw", LEARNER), *[(k, v) for k, v in outs.items() if v]]:
    p = jp.prepare_learner_audio(os.path.join(AC, path)) if not os.path.isabs(path) \
        else jp.prepare_learner_audio(path)
    st = jp.mora_f0_st(p, groups_l)
    print(f"  {name:14} |  r {r(st, centre(nat58)):+.3f}  RMSE {rmse(centre(st), centre(nat58)):5.2f}"
          f" |  r {r(st, centre(tmpl)):+.3f}  RMSE {rmse(centre(st), centre(tmpl)):5.2f}")
