#!/bin/bash
set -u
SRC=/mnt/d/自研模型/seed-vc/runs/ja_accent_v1
DST=/mnt/d/自研模型/accent-conversion/checkpoints/ja_accent_v1
mkdir -p "$DST"
cp -v "$SRC/CFM_epoch_00015_step_01000.pth" "$DST/"
cp -v "$SRC/vc_wrapper.yaml" "$DST/"
ls -la "$DST"
