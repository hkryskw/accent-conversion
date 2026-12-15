#!/bin/bash
echo "=== dataset size ==="
du -sh /mnt/d/自研模型/accent-conversion/dataset
ls /mnt/d/自研模型/accent-conversion/dataset
echo "=== parquet files ==="
ls /mnt/d/自研模型/accent-conversion/dataset/phones | wc -l
echo "=== pyopenjtalk ==="
/root/ac-env/bin/python - <<'EOF'
import pyopenjtalk
print("pyopenjtalk", pyopenjtalk.__version__, "OK")
EOF
echo "=== disk ==="
df -h /mnt/d | tail -1
