#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

echo "######## offset mode (new default) ########"
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav \
    --utt VOICEACTRESS100_003 --mode offset \
    --out samples/VOICEACTRESS100_003_standard_take3_pitchfix_offset.wav 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"

echo
echo "######## など 段落前后对比：原始 / replace / offset ########"
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import os, sys
import numpy as np, pyworld as pw, soundfile as sf
AC="/mnt/d/自研模型/accent-conversion"; sys.path.insert(0, os.path.join(AC,"scripts"))
import jvs_prosody as jp
from align_phones import align
UTT="VOICEACTRESS100_003"; TEXT=jp.transcripts()[UTT]
CKPT=os.path.join(AC,"dataset","ctc","ctc_testaudio.pt")
D=os.path.join(AC,"samples")
FILES={
 "原始":"VOICEACTRESS100_003_standard_take3.wav",
 "replace":"VOICEACTRESS100_003_standard_take3_pitchfix.wav",
 "offset":"VOICEACTRESS100_003_standard_take3_pitchfix_offset.wav",
}
prep=jp.prepare_learner_audio(os.path.join(D,"VOICEACTRESS100_003_standard_take3.wav"))
spans,_=align(prep,TEXT,CKPT)
groups=jp.group_morae([(s["start"],s["end"],s["phone"]) for s in spans if s["start"] is not None])
def f0_track(path):
    y,s=sf.read(path,dtype="float64")
    if y.ndim>1: y=y.mean(axis=1)
    f0,t=pw.harvest(y,s,f0_floor=60,f0_ceil=500,frame_period=5.0)
    return f0,t
print(f"{'file':9} " + " ".join(f"{n:>8}" for n in ["タ21","イ22","ナ23","ド24","ニ25"]))
tracks={}
for name,fn in FILES.items():
    p=os.path.join(D,fn)
    if not os.path.exists(p): continue
    f0,t=f0_track(p); tracks[name]=(f0,t)
    vals=[]
    for idx in (20,21,22,23,24):
        g=groups[idx]; sel=(t>=g[0][0])&(t<g[-1][1])&(f0>0)
        vals.append(float(np.median(f0[sel])) if sel.sum()>=2 else float("nan"))
    print(f"{name:9} " + " ".join(f"{v:8.1f}" for v in vals))
print()
# within-mora rise of など (ナ->ド)
for name,(f0,t) in tracks.items():
    def med(i):
        g=groups[i]; sel=(t>=g[0][0])&(t<g[-1][1])&(f0>0)
        return float(np.median(f0[sel])) if sel.sum()>=2 else float("nan")
    a,b=med(22),med(23)
    st=12*np.log2(b/a) if a>0 and b>0 else float("nan")
    print(f"  {name:9} など 内部走向 ナ={a:.0f}Hz ド={b:.0f}Hz  Δ={st:+.2f} 半音")
PY
