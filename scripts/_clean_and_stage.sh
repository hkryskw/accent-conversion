#!/bin/bash
cd /mnt/d/自研模型/accent-conversion || exit 1
rm -f my_shadowing_16k/_self_control.wav my_shadowing_16k/_native_control_*.wav
ls my_shadowing_16k | grep -E '^_' || echo "stray files cleaned"
cd release
git add -A
echo "staged files: $(git ls-files | wc -l)"
git status --short | head -5
