#!/bin/bash
set -u
cd /mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python

echo "=== rec15 WORLD (default low) ==="
$PY -u scripts/repair_with_style.py --wav samples/rec15/rec15.wav \
  --text-file samples/rec15/rec15.txt --engine world --out samples/rec15/rec15_world.wav 2>&1 \
  | grep -E 'r_before|r_after|offset|peak|时长|输出音域'
echo
echo "=== rec16 WORLD (low) ==="
$PY -u scripts/repair_with_style.py --wav samples/rec16/rec16.wav \
  --text-file samples/rec16/rec16.txt --engine world --out samples/rec16/rec16_world.wav 2>&1 \
  | grep -E 'r_before|r_after|offset|peak|时长|输出音域'
echo
echo "=== rec16 WORLD (force 1.0/8) ==="
$PY -u scripts/repair_with_style.py --wav samples/rec16/rec16.wav \
  --text-file samples/rec16/rec16.txt --engine world --strength 1.0 --max-shift-st 8.0 \
  --out samples/rec16/rec16_world_force.wav 2>&1 \
  | grep -E 'r_before|r_after|offset|peak|时长|输出音域'
echo
echo "=== rec17 WORLD (low) already exists ==="
ls -la samples/rec17/rec17_fixed_world.wav
