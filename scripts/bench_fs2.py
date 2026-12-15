#!/usr/bin/env python3
"""Where does the 0.65 s/batch go: the model, or the data pipeline?"""
import os
import sys
import time

import torch
import torch.nn.functional as F

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from train_fs2_v2 import FastSpeech2V2, frames_from_dur  # noqa: E402

dev = "cuda"
for (B, L) in ((24, 700), (24, 1200), (48, 700)):
    model = FastSpeech2V2(41, 95).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    ph = torch.randint(1, 40, (B, 100), device=dev)
    dur = torch.full((B, 100), 80.0, device=dev)
    mel = torch.randn(B, L, 80, device=dev)
    # warmup
    for _ in range(3):
        with torch.amp.autocast("cuda"):
            out = model(ph, torch.zeros(B, dtype=torch.long, device=dev), dur_ms=dur,
                        mel_len=L)
            loss = F.l1_loss(out["mel"], mel)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    t0 = time.time()
    n = 10
    for _ in range(n):
        with torch.amp.autocast("cuda"):
            out = model(ph, torch.zeros(B, dtype=torch.long, device=dev), dur_ms=dur,
                        mel_len=L)
            t = min(out["mel"].shape[1], mel.shape[1])
            loss = F.l1_loss(out["mel"][:, :t], mel[:, :t])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(f"B={B:3d} L={L:5d}: {dt*1000:6.1f} ms/batch   {dt/B*1000:5.1f} ms/sample   "
          f"max_mem={torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    del model
    torch.cuda.empty_cache()
