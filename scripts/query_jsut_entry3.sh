#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
cd /mnt/d/自研模型/espnet_models || exit 1
"$VPY" - <<'EOF'
from espnet_model_zoo.downloader import ModelDownloader
d = ModelDownloader()
df = d.data_frame
print("columns:", list(df.columns))
row = df[df["name"] == "kan-bayashi/jsut_fastspeech2"]
print("rows:", len(row))
if len(row):
    for c in df.columns:
        v = row.iloc[0][c]
        s = str(v)
        print(f"  {c}: {s[:100]}")
EOF
