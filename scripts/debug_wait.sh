#!/bin/bash
echo "=== pgrep matches ==="
pgrep -af 'train_ctc.py.*ctc_model_d2'
echo "pgrep exit=$?"
echo "=== p2_auto state ==="
ps -o pid,stat,wchan:24,cmd -p 205819 2>/dev/null
echo "=== children ==="
ps --ppid 205819 -o pid,stat,cmd 2>/dev/null
