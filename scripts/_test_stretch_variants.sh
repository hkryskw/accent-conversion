#!/usr/bin/env bash
# Isolate the time-stretcher. Same repaired audio, same 1.425x, four stretcher settings.
# The "two people talking" complaint is a phasiness/doubling artefact of time compression,
# and rubberband exposes options that specifically suppress it (transients, window, formant)
# which the default invocation does not use.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

SRC="samples/take3_fix_nospeed.wav"
OUT="samples/AB_stretch"
mkdir -p "$OUT"
R=1.425

run () {  # name, filter
  ffmpeg -y -v error -i "$SRC" -filter:a "$2" -ac 1 "$OUT/$1.wav" || echo "FAIL $1"
}

run "1_rb_default"  "rubberband=tempo=$R:pitch=1.0:pitchq=quality"
run "2_rb_crisp"    "rubberband=tempo=$R:pitch=1.0:pitchq=quality:transients=crisp:formant=preserved"
run "3_rb_longwin"  "rubberband=tempo=$R:pitch=1.0:pitchq=quality:window=long:smoothing=on"
run "4_atempo"      "atempo=$R"

echo "=== 产出 ==="
for f in "$OUT"/*.wav; do
  printf '  %-34s ' "$(basename "$f")"
  /root/ac-env/bin/python - "$f" <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import sys, soundfile as sf
import numpy as np, pyworld as pw
p = sys.argv[1]
y, sr = sf.read(p, dtype="float64")
if y.ndim > 1: y = y.mean(axis=1)
f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
v = f0[f0 > 0]
# spectral flatness of the voiced part: phasiness raises the noise floor between harmonics
import librosa
D = np.abs(librosa.stft(y.astype("float32"), n_fft=2048, hop_length=512))
flat = float(np.mean(librosa.feature.spectral_flatness(S=D)))
print(f"dur {len(y)/sr:5.2f}s  F0med {np.median(v):6.1f}Hz  flatness {flat:.5f}")
PY
done
