#!/bin/bash
set -u
PY=/root/ac-env/bin/python
OUT=/mnt/d/自研模型/accent-conversion/tts_test
mkdir -p "$OUT"
TEXT="明日の会議は九時から始まります。資料を準備しておいてください。"

echo "=== [1] edge-tts (network, MS neural voices) ==="
$PY -m pip install --no-cache-dir edge-tts 2>&1 | tail -3
$PY - <<EOF
import asyncio, edge_tts, traceback
async def main():
    try:
        voices = [v["ShortName"] for v in await edge_tts.list_voices() if v["Locale"].startswith("ja-")]
        print("ja voices:", voices[:6])
        tts = edge_tts.Communicate("$TEXT", "ja-JP-NanamiNeural")
        await tts.save("$OUT/edge_test.mp3")
        print("EDGE_OK")
    except Exception:
        traceback.print_exc(); print("EDGE_FAIL")
asyncio.run(main())
EOF
ls -la "$OUT" 2>/dev/null

echo "=== [2] ffmpeg convert + duration ==="
if [ -f "$OUT/edge_test.mp3" ]; then
  ffmpeg -y -v error -i "$OUT/edge_test.mp3" -ac 1 -ar 24000 "$OUT/edge_test.wav"
  ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT/edge_test.wav"
fi
