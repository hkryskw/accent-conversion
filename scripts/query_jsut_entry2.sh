#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
"$VPY" - <<'EOF'
from espnet_model_zoo.downloader import ModelDownloader
d = ModelDownloader()
df = getattr(d, "df", None) or getattr(d, "data", None)
if df is None:
    import inspect
    print([a for a in dir(d) if not a.startswith("_")])
else:
    print("columns:", list(df.columns))
    row = df[df["name"] == "kan-bayashi/jsut_fastspeech2"]
    if len(row):
        for c in df.columns:
            v = row.iloc[0][c]
            if isinstance(v, str) and len(v) > 120:
                v = v[:120] + "..."
            print(f"  {c}: {v}")
EOF
