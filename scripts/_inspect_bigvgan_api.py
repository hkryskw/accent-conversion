#!/usr/bin/env python3
"""Inspect BigVGAN's expected input: forward signature and the exact mel frontend."""
import inspect
import sys

sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
from modules.bigvgan import bigvgan, meldataset  # noqa: E402

print("=== BigVGAN.forward signature ===")
print(inspect.signature(bigvgan.BigVGAN.forward))
src = inspect.getsource(bigvgan.BigVGAN.forward)
print(src[:1500])

print("\n=== meldataset TActor / mel function ===")
src2 = inspect.getsource(meldataset)
for line in src2.splitlines():
    if any(t in line for t in ("def mel_spectrogram", "torch.log", "clamp", "mel = ", "mel_basis",
                               "spectral_normalize", "log_mel", "normalize")):
        print("  ", line.strip()[:150])
