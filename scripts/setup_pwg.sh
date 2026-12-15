#!/bin/bash
set -u
VPY=/root/espnet-env/bin/python
echo "=== try parallel_wavegan with --no-build-isolation ==="
"$VPY" -m pip install -q --no-build-isolation "parallel_wavegan==0.6.1" 2>&1 | tail -8
"$VPY" -c "import parallel_wavegan; print('pwg ok', parallel_wavegan.__version__)" 2>&1 | tail -2
echo "=== deps probe ==="
for i in $(seq 1 12); do
  out=$("$VPY" -c "from parallel_wavegan.models import ParallelWaveGANGenerator" 2>&1)
  if [ $? -eq 0 ]; then echo "PWG OK"; break; fi
  echo "round $i: $(echo "$out" | tail -1)"
  miss=$(echo "$out" | grep -oP "No module named '\K[^'.]+" | head -1)
  [ -z "$miss" ] && { echo "$out" | tail -6; break; }
  "$VPY" -m pip install -q "$miss" 2>&1 | tail -1 || break
done
