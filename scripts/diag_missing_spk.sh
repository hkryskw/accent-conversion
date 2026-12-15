#!/bin/bash
for s in jvs006 jvs028 jvs010 jvs037 jvs058; do
  P=/mnt/d/自研模型/jvs_ver1/jvs_ver1/$s
  echo "=== $s ==="
  ls "$P" 2>/dev/null | tr '\n' ' '; echo
  echo -n "parallel100 items: "; ls "$P/parallel100" 2>/dev/null | tr '\n' ' '; echo
  echo -n "  lab/mon: "; ls "$P/parallel100/lab/mon" 2>/dev/null | wc -l
  echo -n "  lab/ful: "; ls "$P/parallel100/lab/ful" 2>/dev/null | wc -l
  echo -n "  wav:     "; ls "$P/parallel100/wav24kHz16bit" 2>/dev/null | wc -l
  echo -n "  nonpara wav: "; ls "$P/nonpara30/wav24kHz16bit" 2>/dev/null | wc -l
done
