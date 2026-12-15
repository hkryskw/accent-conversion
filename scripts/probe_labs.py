#!/usr/bin/env python3
"""Probe JVS label files: verify monophone and full-context annotations align 1:1,
and decode the HTS context fields we need (mora position, accent phrase, nucleus)."""
import os
import re

ROOT = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
SPK = "jvs001"
UTT = "VOICEACTRESS100_001"
MON = os.path.join(ROOT, SPK, "parallel100", "lab", "mon", UTT + ".lab")
FUL = os.path.join(ROOT, SPK, "parallel100", "lab", "ful", UTT + ".lab")


def parse_mon(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s, e, ph = line.split()[:3]
            out.append((float(s), float(e), ph))
    return out


def parse_ful(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            s, e = float(parts[0]), float(parts[1])
            ctx = parts[2]
            out.append((s, e, ctx))
    return out


def field(ctx, key):
    m = re.search(rf"/{key}:([^/]+)", ctx)
    return m.group(1) if m else None


mon = parse_mon(MON)
ful = parse_ful(FUL)
print(f"mon lines={len(mon)}  ful lines={len(ful)}")
same_time = all(abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
                for a, b in zip(mon, ful))
print(f"timestamps identical: {same_time}")

print(f"\n{'#':>3}{'phone':>7}{'dur_ms':>8}{'A':>12}{'F':>22}{'J':>10}{'K':>10}")
for i, ((s, e, ph), (_, _, ctx)) in enumerate(zip(mon, ful)):
    if i > 14:
        break
    print(f"{i:>3}{ph:>7}{(e-s)*1000:>8.0f}{str(field(ctx,'A')):>12}{str(field(ctx,'F')):>22}"
          f"{str(field(ctx,'J')):>10}{str(field(ctx,'K')):>10}")

phones = [p for _, _, p in mon]
print(f"\nunique phones ({len(set(phones))}): {' '.join(sorted(set(phones)))}")
print(f"total dur={sum(e-s for s,e,_ in mon):.2f}s  "
      f"n_pau={phones.count('pau')}  n_sil={phones.count('sil')}")
