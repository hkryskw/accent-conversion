#!/usr/bin/env python3
"""Acceptance test for the joint FastSpeech2 (runs automatically after training).

  1. f0_stats comparison: jsut / jvs001 (M) / jvs002 (F) / user
  2. s10_bypass (learner durations + learner relative F0) and s10_pred (model prosody)
     -> mel*STD+MEAN -> BigVGAN -> peak limited to 0.7 -> peak/rms + ASR CER
  3. mitte_fixed: delete the extra sokuon from 後ろにみってください and re-synthesise
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)
from train_fs2_joint import FS2, FRAME_MS, mel22_of, user_utterances, SR  # noqa: E402
from prosody_features import phones_from_text  # noqa: E402

CK = os.path.join(AC, "checkpoints", "fs2_joint.pt")
AUD = os.path.join(AC, "baseline_outputs", "v2_joint")
D16 = os.path.join(AC, "my_shadowing_16k")
os.makedirs(AUD, exist_ok=True)
LOG = open(os.path.join(AC, "dataset", "acceptance_v2.log"), "w", encoding="utf-8")


def say(s):
    print(s)
    LOG.write(str(s) + "\n")
    LOG.flush()


def vocoder():
    sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
    from modules.bigvgan import bigvgan
    v = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x",
                                        use_cuda_kernel=False)
    v.remove_weight_norm()
    return v.eval().cuda()


def to_wav(voc, mel_norm, mean, std, out):
    dev = mel_norm.device
    mel = mel_norm * torch.as_tensor(std, dtype=torch.float32, device=dev) + \
        torch.as_tensor(mean, dtype=torch.float32, device=dev)
    with torch.no_grad():
        w = voc(mel.transpose(1, 2).cuda()).squeeze().detach().cpu().numpy()
    pk = float(np.abs(w).max())
    if pk > 0.7:
        w = w / pk * 0.7
    sf.write(out, w, SR)
    y, _ = sf.read(out, dtype="float32")
    rms = float(np.sqrt((y ** 2).mean()) + 1e-12)
    return float(np.abs(y).max()), 20 * np.log10(rms + 1e-12)


def asr_cer(path, ref):
    out = "/tmp/acc_asr.json"
    subprocess.run(["/root/mlenv/bin/python", os.path.join(SCRIPTS, "ac_asr.py"),
                    out, path], capture_output=True, text=True)
    hyp = ""
    if os.path.exists(out):
        d = json.load(open(out, encoding="utf-8"))
        entry = d[0] if isinstance(d, list) else list(d.values())[0]
        hyp = entry["text"] if isinstance(entry, dict) else str(entry)
    import jiwer
    import re
    import unicodedata

    def norm(s):
        s = unicodedata.normalize("NFKC", s)
        return re.sub(r"[\s、。,.!?！？「」『』（）()・…ー~〜]", "", s)
    cer = jiwer.cer(norm(ref), norm(hyp)) if hyp else 1.0
    return hyp, cer


def main():
    ck = torch.load(CK, map_location="cpu")
    vocab, spk2id = ck["phone_vocab"], dict(ck["spk2id"])
    mean = np.load(os.path.join(AC, "checkpoints", "mel_mean.npy"))
    std = np.load(os.path.join(AC, "checkpoints", "mel_std.npy"))
    f0s = json.load(open(os.path.join(AC, "dataset", "f0_stats.json"), encoding="utf-8"))

    say("=== 1. per-speaker log-F0 statistics (voiced phones) ===")
    for k in ("jvs001", "jvs002", "user"):
        if k in f0s:
            say(f"  {k:8} log-mean {f0s[k][0]:.4f}  log-std {f0s[k][1]:.4f}  "
                f"-> median {np.exp(f0s[k][0]):.1f} Hz")
    say(f"  (jsut is not in our data; its own stats are separate)")

    model = FS2(len(vocab) + 1, len(spk2id))
    model.load_state_dict(ck["model"])
    model = model.cuda().eval()
    voc = vocoder()

    utts = user_utterances(os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt"))
    by_name = {os.path.basename(u["path"]): u for u in utts}
    um, us = f0s["user"]

    def norm_f0(f0_list):
        f0 = np.array(f0_list, dtype="float32")
        uv = (f0 > 0).astype("float32")
        fn = np.where(f0 > 0, (np.log(np.maximum(f0, 1e-3)) - um) / us, 0.0)
        return torch.tensor([fn.tolist()], dtype=torch.float32).cuda(), \
            torch.tensor([uv.tolist()], dtype=torch.float32).cuda()

    say("\n=== 2. s10 bypass / pred ===")
    text = json.load(open(os.path.join(D16, "transcripts.json"), encoding="utf-8"))["s10.wav"]
    u = by_name["s10.wav"]
    ph = [vocab[p] for p in u["phones"]]
    dur = torch.tensor([u["dur_ms"]], dtype=torch.float32).cuda()
    fn, uv = norm_f0(u["f0_hz"])
    with torch.no_grad():
        out_b = model(torch.tensor([ph]).cuda(), torch.tensor([spk2id["user"]]).cuda(),
                      dur_ms=dur, f0_norm=fn, uv=uv)["post"]
        out_p = model(torch.tensor([ph]).cuda(), torch.tensor([spk2id["user"]]).cuda())["post"]
    for tag, mel in (("bypass", out_b), ("pred", out_p)):
        p = os.path.join(AUD, f"s10_{tag}.wav")
        pk, rms = to_wav(voc, mel, mean, std, p)
        hyp, cer = asr_cer(p, text)
        say(f"  s10_{tag}: peak={pk:.3f} rms={rms:.1f} dBFS  CER={cer:.3f}")
        say(f"    asr: {hyp}")
        say(f"    ref: {text}")

    say("\n=== 3. mitte_fixed (delete the extra sokuon) ===")
    u2 = by_name.get("後ろにみってください.wav")
    if u2 is None:
        say("  (recording not found)")
    else:
        ph2, d2, f2 = [], [], []
        for p, d, f in zip(u2["phones"], u2["dur_ms"], u2["f0_hz"]):
            if p == "cl":
                say(f"  removing sokuon cl (was {d:.1f} ms)")
                continue
            ph2.append(vocab[p])
            d2.append(d)
            f2.append(f)
        fn2, uv2 = norm_f0(f2)
        with torch.no_grad():
            mel = model(torch.tensor([ph2]).cuda(),
                        torch.tensor([spk2id["user"]]).cuda(),
                        dur_ms=torch.tensor([d2], dtype=torch.float32).cuda(),
                        f0_norm=fn2, uv=uv2)["post"]
        p = os.path.join(AUD, "mitte_fixed.wav")
        pk, rms = to_wav(voc, mel, mean, std, p)
        hyp, cer = asr_cer(p, "うしろにみてください")
        say(f"  mitte_fixed: peak={pk:.3f} rms={rms:.1f} dBFS  CER={cer:.3f}")
        say(f"    asr: {hyp}")
    say("\n=== DONE ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        with open(os.path.join(AC, "dataset", "acceptance_v2.log"), "a",
                  encoding="utf-8") as f:
            f.write("\nFAILED\n")
        raise
