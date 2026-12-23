#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion || exit 1
# 1) sync code + docs into the release package
rsync -a --exclude '__pycache__' scripts/ release/scripts/
cp accent_api.py release/accent_api.py
cp README.md release/README.md
# 2) rebuild the blind package with the PSOLA repairs
/root/ac-env/bin/python -u scripts/_make_blind_package.py 2>&1 | tail -2
# 3) smoke-test the RELEASE copy with the new default engine
cd release
/root/ac-env/bin/python -u accent_api.py repair --wav ../samples/rec17/rec17.wav \
  --text "心からの自信が満ちた" --out ../samples/rec17/rec17_release_psola.wav \
  2>&1 | tail -3
/root/ac-env/bin/python -u accent_api.py analyze --wav ../samples/rec17/rec17.wav \
  --text "心からの自信が満ちた" 2>&1 | tail -2
echo SYNC_AND_SMOKE_DONE
