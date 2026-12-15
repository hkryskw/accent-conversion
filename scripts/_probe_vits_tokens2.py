#!/usr/bin/env python3
"""Find the token list inside Text2Speech."""
import glob
import os

LOCAL = "/mnt/d/自研模型/espnet_models/jvs001_vits"
cfg = glob.glob(os.path.join(LOCAL, "**", "config.yaml"), recursive=True)
ck = glob.glob(os.path.join(LOCAL, "**", "*.pth"), recursive=True)
from espnet2.bin.tts_inference import Text2Speech

tts = Text2Speech(train_config=cfg[0], model_file=ck[0], device="cpu")
print("attrs:", [a for a in dir(tts) if "token" in a.lower() or "pre" in a.lower()
                 or "front" in a.lower()], flush=True)
pf = tts.preprocess_fn
print("preprocess_fn type:", type(pf))
print("preprocess_fn attrs:", [a for a in dir(pf) if not a.startswith("__")][:40])
for a in ("token_list", "text2id", "tokenizer"):
    if hasattr(pf, a):
        print(a, ":", getattr(pf, a))
if hasattr(pf, "tokenizer"):
    tk = pf.tokenizer
    print("tokenizer attrs:", [x for x in dir(tk) if "token" in x.lower() or "list" in x.lower()])
