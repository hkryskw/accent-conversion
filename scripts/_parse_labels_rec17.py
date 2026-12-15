#!/usr/bin/env python3
"""Parse OpenJTalk HTS labels for accent-phrase / accent-nucleus positions (rec17 text)."""
import pyopenjtalk

TEXT = "心からの自信が満ちた"
labels = pyopenjtalk.extract_fullcontext(TEXT)
print("n labels:", len(labels))
for lb in labels:
    fields = lb.split("/")
    phone_ctx = lb.split("/")[0]
    # phone is after the last '-' and before '+' in the first field
    try:
        p = phone_ctx.split("-")[-1].split("+")[0]
    except Exception:
        p = "?"
    # A field is usually fields[1] "A:x+y+z"
    print(f"  {p:6} | A={fields[1] if len(fields)>1 else '?'} | B={fields[2] if len(fields)>2 else '?'}")
