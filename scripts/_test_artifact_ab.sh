#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py \
  && echo COMPILE_OK

mkdir -p samples/AB_artifact
echo "=== 自适应策略下的结果（默认参数）==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav \
    --utt VOICEACTRESS100_003 --engine world --tempo-native \
    --out samples/AB_artifact/B_repair_then_tempo.wav 2>&1 \
  | grep -E 'r_after|strength|applied|after_s|clamped|final_dur'

echo
echo "=== 先压缩再修复 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take3.wav \
    --utt VOICEACTRESS100_003 --engine world --tempo-native --tempo-first \
    --out samples/AB_artifact/C_tempo_then_repair.wav 2>&1 \
  | grep -E 'r_after|strength|applied|after_s|clamped|final_dur'

echo
echo "=== A：只做倍速，不做任何音调修复（关键对照）==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, sys
sys.path.insert(0, "scripts")
from tempo_align import stretch_rate
db = json.load(open("dataset/jvs_sentence_duration.json", encoding="utf-8"))
base = db["VOICEACTRESS100_003"]["median_s"]
import soundfile as sf
src = "samples/VOICEACTRESS100_003_standard_take3.wav"
cur = sf.info(src).duration
ratio = cur / base
# same adaptive policy as sentence_repair
NEAR, FAR, S_NEAR, S_FAR = 1.15, 1.50, 0.35, 0.85
r = min(ratio, FAR)
s = S_NEAR if r <= NEAR else S_NEAR + (r - NEAR) / (FAR - NEAR) * (S_FAR - S_NEAR)
applied = 1.0 + s * (r - 1.0)
stretch_rate(src, "samples/AB_artifact/A_tempo_only.wav", applied)
print(f"  ratio={ratio:.3f} strength={s:.3f} applied={applied:.3f}")
print(f"  dur {cur:.2f}s -> {sf.info('samples/AB_artifact/A_tempo_only.wav').duration:.2f}s")
PY

echo
echo "=== 三个文件时长 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, os, soundfile as sf
base = json.load(open("dataset/jvs_sentence_duration.json"))["VOICEACTRESS100_003"]["median_s"]
print(f"  {'母语中位':10} {base:6.2f}s")
for f in ("A_tempo_only.wav", "B_repair_then_tempo.wav", "C_tempo_then_repair.wav"):
    p = os.path.join("samples/AB_artifact", f)
    if os.path.exists(p):
        d = sf.info(p).duration
        print(f"  {f:26} {d:6.2f}s  相对母语 {d/base:5.2f}x")
PY
