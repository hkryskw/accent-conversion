#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
"$VPY" - <<'EOF'
from espnet_model_zoo.downloader import ModelDownloader
d = ModelDownloader()
df = d.data_frame
names = df["name"].astype(str)
voc = df[names.str.contains("parallel_wavegan", case=False, na=False)]
print("vocoder entries:", len(voc))
jp = voc[names[df.index].str.contains("jsut|jvs", case=False, na=False)]
print("japanese-named vocoders:", len(jp))
for _, r in jp.iterrows():
    print(f"  {r['name']}  fs={r['fs']}  {str(r['url'])[:90]}")
print("\nsample vocoder names:")
for n in list(voc["name"].astype(str))[:15]:
    print("  ", n)
EOF
