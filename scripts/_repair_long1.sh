#!/usr/bin/env bash
# Repair each sentence of the 26 s take against its own text, then splice with the original
# pause between them. No tempo change is applied so the splice positions stay exact.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

for part in part1 part2; do
  echo "=== $part ==="
  TEXT=$(/root/ac-env/bin/python - "$part" <<'PY'
import json, sys
m = json.load(open("samples/long1/parts.json", encoding="utf-8"))
print(next(p["text"] for p in m if p["name"] == sys.argv[1]))
PY
)
  /root/ac-env/bin/python -u scripts/sentence_repair.py \
      --wav "samples/long1/${part}.wav" --text "$TEXT" --engine world \
      --out "samples/long1/${part}_fixed.wav" 2>&1 \
    | grep -E 'r_before|r_after|r_after_method|标准来源'
done

echo
echo "=== 拼接 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import json, os
import numpy as np, soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
src = os.path.join(AC, "samples/long1/long13.wav")
y, sr = sf.read(src, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)

parts = json.load(open(os.path.join(AC, "samples/long1/parts.json"), encoding="utf-8"))
p1, p2 = parts
f1, _ = sf.read(os.path.join(AC, "samples/long1/part1_fixed.wav"), dtype="float64")
f2, _ = sf.read(os.path.join(AC, "samples/long1/part2_fixed.wav"), dtype="float64")
if f1.ndim > 1:
    f1 = f1.mean(axis=1)
if f2.ndim > 1:
    f2 = f2.mean(axis=1)

# keep the original audio before part1, between the parts, and after part2
head = y[:int(p1["t0"] * sr)]
gap = y[int(p1["t1"] * sr):int(p2["t0"] * sr)]
tail = y[int(p2["t1"] * sr):]

def ramp(n):
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return 0.5 - 0.5 * np.cos(np.pi * t)

def join(a, b, ms=15.0):
    n = min(int(sr * ms / 1000.0), len(a), len(b))
    if n < 2:
        return np.concatenate([a, b])
    up = ramp(n)
    return np.concatenate([a[:-n], a[-n:] * (1 - up) + b[:n] * up, b[n:]])

out = np.concatenate([head, f1[:int((p1["t1"] - p1["t0"]) * sr)]])
out = join(out, gap)
out = join(out, f2[:int((p2["t1"] - p2["t0"]) * sr)])
out = join(out, tail)
dst = os.path.join(AC, "samples/long1/long13_fixed.wav")
sf.write(dst, out.astype("float32"), sr)
print(f"  in {len(y)/sr:.2f}s -> out {len(out)/sr:.2f}s")
print(f"  head {len(head)/sr:.2f}s  gap {len(gap)/sr:.2f}s  tail {len(tail)/sr:.2f}s")

# loudness-matched pair
TARGET = 10 ** (-1.0 / 20)
for tag, s in (("long13_before", y), ("long13_after", out)):
    pk = float(np.abs(s).max())
    p = os.path.join(AC, "samples/long1", f"{tag}.wav")
    sf.write(p, (s * (TARGET / pk)).astype("float32"), sr)
    print(f"  {tag}: {len(s)/sr:.2f}s  gain {20*np.log10(TARGET/pk):+.1f} dB -> {p}")
PY
