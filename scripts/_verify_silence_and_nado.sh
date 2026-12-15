#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

for m in offset replace; do
  echo "######## mode=$m ########"
  /root/ac-env/bin/python -u scripts/sentence_repair.py \
      --wav samples/VOICEACTRESS100_003_standard_take3.wav \
      --utt VOICEACTRESS100_003 --mode "$m" \
      --out "samples/take3_fix_${m}.wav" 2>&1 \
    | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"
  echo
done

echo "######## 静音段 / など 检查 ########"
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import os, sys
import numpy as np, pyworld as pw, soundfile as sf
AC="/mnt/d/自研模型/accent-conversion"; sys.path.insert(0, os.path.join(AC,"scripts"))
import jvs_prosody as jp
from align_phones import align
UTT="VOICEACTRESS100_003"; TEXT=jp.transcripts()[UTT]
CKPT=os.path.join(AC,"dataset","ctc","ctc_testaudio.pt")
D=os.path.join(AC,"samples")
F={"原始":"VOICEACTRESS100_003_standard_take3.wav",
   "offset":"take3_fix_offset.wav","replace":"take3_fix_replace.wav"}
prep=jp.prepare_learner_audio(os.path.join(D,"VOICEACTRESS100_003_standard_take3.wav"))
spans,_=align(prep,TEXT,CKPT)
g=jp.group_morae([(s["start"],s["end"],s["phone"]) for s in spans if s["start"] is not None])

print(f"{'file':9} {'静音拍15 F0':>12} {'静音拍15 rms':>13} {'など Δ(半音)':>14}")
for name,fn in F.items():
    p=os.path.join(D,fn)
    if not os.path.exists(p): continue
    y,s=sf.read(p,dtype="float64")
    if y.ndim>1: y=y.mean(axis=1)
    f0,t=pw.harvest(y,s,f0_floor=60,f0_ceil=500,frame_period=5.0)
    def rng(i):
        a,b=g[i][0][0],g[i][-1][1]
        return (t>=a)&(t<b)
    sel=rng(14)
    f0v=float(np.median(f0[sel][f0[sel]>0])) if (f0[sel]>0).any() else 0.0
    i0,i1=int(g[14][0][0]*s),int(g[14][-1][1]*s)
    seg=y[i0:i1] if i0<len(y) else np.zeros(1)
    rms=float(np.sqrt((seg**2).mean()))
    def med(i):
        s2=rng(i)
        return float(np.median(f0[s2][f0[s2]>0])) if (f0[s2]>0).any() else float("nan")
    na,do=med(22),med(23)
    st=12*np.log2(do/na) if na>0 and do>0 else float("nan")
    print(f"{name:9} {f0v:12.1f} {rms:13.5f} {st:+14.2f}")
PY
