#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion
rm -rf release
mkdir -p release/dataset/ctc release/dataset/prosody_seq_probe release/examples
cp accent_api.py requirements.txt README.md release/
cp -r scripts release/scripts
find release/scripts -name '__pycache__' -type d -prune -exec rm -rf {} +
cp dataset/ctc/ctc_testaudio.pt release/dataset/ctc/
cp dataset/prosody_seq_probe/model_final.pt release/dataset/prosody_seq_probe/
cp dataset/prosody_seq_probe/result.json release/dataset/prosody_seq_probe/ 2>/dev/null || true
cp dataset/jvs100_style_vectors.npz release/dataset/
cp dataset/jvs_sentence_std_100.npz release/dataset/
cp dataset/jvs_sentence_std_100.json release/dataset/
du -sh release
ls release
