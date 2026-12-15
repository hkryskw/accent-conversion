#!/usr/bin/env python3
"""Any-text accent conversion: TTS supplies the content, Seed-VC supplies your timbre.

    arbitrary Japanese text
      -> edge-tts (native Japanese neural voice: content + correct morae + native prosody)
      -> Seed-VC V2 style=OFF with the learner's own recording as timbre reference
      -> the learner's voice speaking the text with native pronunciation

This closes the gap that `native` policy had: it only worked for sentences that
already existed in JVS. Any text can now go through.
"""
import argparse
import asyncio
import os
import subprocess
import sys

AC = "/mnt/d/自研模型/accent-conversion"
SEEDVC = "/mnt/d/自研模型/seed-vc"


def tts(text, voice, out_wav):
    import edge_tts
    mp3 = out_wav.replace(".wav", ".mp3")

    async def run():
        await edge_tts.Communicate(text, voice).save(mp3)

    asyncio.run(run())
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp3, "-ac", "1", "-ar", "24000",
                    out_wav], check=True)
    os.remove(mp3)
    return out_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--ref", default=os.path.join(AC, "my_shadowing_16k", "s10.wav"),
                    help="a clean recording of the learner (timbre reference)")
    ap.add_argument("--voice", default="ja-JP-KeitaNeural")
    ap.add_argument("--out", default=os.path.join(AC, "baseline_outputs", "any_text"))
    ap.add_argument("--diffusion-steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tts_wav = os.path.join(args.out, "tts.wav")
    print(f"[tts] {args.voice} -> {tts_wav}")
    tts(args.text, args.voice, tts_wav)

    sys.path.insert(0, SEEDVC)
    os.chdir(SEEDVC)
    import inference_v2 as iv2
    import argparse as ap2
    import torch

    ns = ap2.Namespace(
        diffusion_steps=args.diffusion_steps, length_adjust=1.0,
        intelligibility_cfg_rate=0.7, similarity_cfg_rate=0.7,
        top_p=0.9, temperature=1.0, repetition_penalty=1.0,
        convert_style=False, anonymization_only=False, compile=False,
        cfm_checkpoint_path=None, ar_checkpoint_path=None,
    )
    torch.manual_seed(args.seed)
    print(f"[vc] content=tts, timbre ref={os.path.basename(args.ref)}")
    audio = iv2.convert_voice_v2(tts_wav, args.ref, ns)
    if audio is None:
        raise SystemExit("conversion failed")
    sr, wav = audio
    out = os.path.join(args.out, "converted.wav")
    import soundfile as sf
    sf.write(out, wav, sr)
    print(f"[ok] {out}")
    print(f"     text: {args.text}")


if __name__ == "__main__":
    main()
