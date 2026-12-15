#!/bin/bash
P=/mnt/d/自研模型/jvs_ver1/jvs_ver1
echo "=== mlenv python ==="
ls -la /root/mlenv/bin/python* 2>/dev/null | head -3
echo "=== /root/models ==="
ls -la /root/models 2>/dev/null
echo "=== venv module ==="
python3 -c 'import venv, ensurepip; print("venv-ok")'
echo "=== jvs parallel100 files ==="
ls "$P/jvs001/parallel100" | head -5
echo "=== jvs parallel100 wav dir count ==="
ls "$P/jvs001/parallel100/wav24kHz16bit" 2>/dev/null | wc -l
echo "=== jvs nonpara30 files ==="
ls "$P/jvs001/nonpara30" | head -5
echo "=== jvs falset10 ==="
ls "$P/jvs001/falset10" | head -5
echo "=== gender_f0range head ==="
head -5 "$P/gender_f0range.txt"
echo "=== gender_f0range lines ==="
wc -l "$P/gender_f0range.txt"
echo "=== transcripts head ==="
head -3 "$P/jvs001/parallel100/transcripts_utf8.txt" 2>/dev/null
echo "=== disk ==="
df -h /mnt/d /root | tail -3
echo "=== internet ==="
timeout 15 curl -sI https://github.com | head -1
timeout 15 curl -sI https://download.pytorch.org/whl/cu126/ | head -1
echo "=== nproc / mem ==="
nproc; free -g | head -2
