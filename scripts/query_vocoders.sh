#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
"$VPY" - <<'EOF'
from espnet_model_zoo.downloader import ModelDownloader
d = ModelDownloader()
df = d.data_frame
print("tasks:", sorted(df["task"].unique()))
voc = df[df["name"].str.contains("parallel_wavegan", case=False, na=False)]
print("vocoder entries:", len(voc))
jp = voc[(voc["lang"].astype(str).str.contains("jp", na=False)) |
         (voc["name"].str.contains("jsut|jvs", case=False, na=False))]
print("japanese vocoders:")
for _, r in jp.iterrows():
    print(f"  {r['name']}  fs={r['fs']}  {str(r['url'])[:80]}")
print("\nall 24k vocoders (first 10):")
v24 = voc[voc["fs"].astype(str) == "24000"]
for _, r in v24.head(10).iterrows():
    print(f"  {r['name']}  lang={r['lang']}")
EOF
