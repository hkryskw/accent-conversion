#!/bin/bash
pkill -f 'train_fs2_v2[.]py' && echo killed || echo "nothing to kill"
sleep 2
pgrep -af 'train_fs2_v2[.]py' || echo "no trainer left"
