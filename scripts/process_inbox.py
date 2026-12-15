#!/usr/bin/env python3
"""Inbox processor.

Modes produced for every dropped recording:
  _raw       your recording, downmixed to 16 kHz mono
  _keep      your pronunciation, timbre normalised, tempo normalised to the target
  _repair    the words you mispronounced replaced by TTS (exact-fill), rest is yours
  _tts       everything from TTS (a voice changer - kept as a reference)

Tempo is normalised in BOTH directions (slower or faster than the target voice).
Text comes from `<name>.txt` if present, else faster-whisper.
A `<name>.fix.txt` (one word per line) overrides the automatic error detection.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
INBOX = os.path.join(AC, "test_inbox")
OUT = os.path.join(INBOX, "out")
WORK = os.path.join(OUT, "_work")
SEEDVC = "/mnt/d/自研模型/seed-vc"
SCRIPTS = os.path.join(AC, "scripts")
MLENV = "/root/mlenv/bin/python"
EXTS = (".wav", ".mp3", ".m4a", ".flac")
TARGET_SPK = "jvs001"

sys.path.insert(0, SCRIPTS)
from phase2_mora import detect, split_morae  # noqa: E402
from mora_report import (analyze as analyze_mora,                  # noqa: E402
                         load_session, update_session)
import pitch_transfer_v2 as pt2  # noqa: E402
from mora_repair import repair as repair_words  # noqa: E402


# ------------------------------------------------------------------ utilities
def to_mono16k(src, dst):
    """Downmix, resample and level-normalise to -25 dBFS.

    The learner's takes are often 20 dB quieter than the training corpus, which alone is
    enough to break phone decoding, so normalisation belongs here, at the entrance.
    """
    from level_norm import load_normalised
    y, sr = load_normalised(src, 16000)
    sf.write(dst, y, sr)
    return dst


def synth_tts(text, dst, voice="ja-JP-KeitaNeural"):
    import asyncio
    import edge_tts
    mp3 = dst.replace(".wav", ".mp3")

    async def run():
        await edge_tts.Communicate(text, voice).save(mp3)

    asyncio.run(run())
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp3, "-ac", "1", "-ar", "24000",
                    dst], check=True)
    os.remove(mp3)
    return dst


def asr_words(paths, out_json):
    subprocess.run([MLENV, os.path.join(SCRIPTS, "asr_words_cli.py"), out_json, *paths],
                   capture_output=True, text=True)
    if not os.path.exists(out_json):
        return {}
    data = json.load(open(out_json, encoding="utf-8"))
    return {os.path.basename(k): v for k, v in data.items()}


def tempo_normalize(path, target_sec):
    """Pitch-preserving tempo change so the file lands on target_sec.

    Delegates to tempo_align so there is ONE implementation, and that one is proven
    pitch-exact against a synthetic tone (tempo_align.py --self-test).
    """
    from tempo_align import stretch_rate
    d = sf.info(path).duration
    if target_sec <= 0.1 or d <= 0.1:
        return 1.0
    ratio = float(np.clip(d / target_sec, 0.5, 2.0))
    if abs(ratio - 1.0) < 0.02:
        return 1.0
    tmp = path + ".t.wav"
    stretch_rate(path, tmp, ratio)
    os.replace(tmp, path)
    return ratio


def fit_len(seg, n):
    """Force a segment to exactly n samples (pitch preserved)."""
    import librosa
    if len(seg) == n:
        return seg.astype("float32")
    if len(seg) < 32:
        return np.resize(seg, n).astype("float32")
    out = librosa.effects.time_stretch(seg.astype("float32"), rate=len(seg) / float(n))
    if len(out) != n:
        out = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(out)), out)
    return out.astype("float32")


def replace_spans(learner_wav, l_spans, tts_wav, t_spans, idxs, out_wav, xfade=0.012):
    """Replace whole token spans with TTS audio, filling each span EXACTLY.

    The earlier splice bug was that the replacement was shorter than the target span,
    so the remainder of the original stayed and both were audible (double articulation).
    Filling exactly removes that failure mode.
    """
    import librosa
    y, sr = sf.read(learner_wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    ty, tsr = sf.read(tts_wav, dtype="float32")
    if ty.ndim > 1:
        ty = ty.mean(axis=1)
    if tsr != sr:
        ty = librosa.resample(ty, orig_sr=tsr, target_sr=sr)

    y = y.copy()
    done = []
    for i in sorted(set(idxs)):
        if i >= len(l_spans) or i >= len(t_spans):
            continue
        l0, l1 = l_spans[i][0], l_spans[i][1]
        t0, t1 = t_spans[i][0], t_spans[i][1]
        n = int(round((l1 - l0) * sr))
        if n < 64 or (t1 - t0) < 0.02:
            continue
        seg = ty[int(t0 * sr):int(t1 * sr)]
        if len(seg) < 32:
            continue
        seg = fit_len(seg, n)
        p0 = max(0, min(int(round(l0 * sr)), len(y) - n))
        win = np.ones(n, dtype="float32")
        k = max(8, min(int(xfade * sr), n // 4))
        ramp = np.linspace(0, 1, k, dtype="float32")
        win[:k] = ramp
        win[-k:] = ramp[::-1]
        y[p0:p0 + n] = y[p0:p0 + n] * (1 - win) + seg * win
        done.append({"token_index": i, "kana": l_spans[i][2] if len(l_spans[i]) > 2 else "",
                     "span": [round(l0, 2), round(l1, 2)]})
    sf.write(out_wav, y, sr)
    return out_wav, done


def bad_tokens(text, errors, forced_lines):
    spans = pt2.token_spans(text)
    counts = [len(split_morae(s["kana"])) for s in spans]
    starts, c = [], 0
    for n in counts:
        starts.append(c)
        c += n
    bad = set()
    for e in errors:
        mi = e.get("mora_index")
        if mi is None:
            continue
        for i, (st, n) in enumerate(zip(starts, counts)):
            if st <= mi < st + n:
                bad.add(i)
                break
    forced = set()
    if forced_lines:
        import pyopenjtalk
        for line in forced_lines:
            want = line.strip()
            if not want:
                continue
            wk = pyopenjtalk.g2p(want, kana=True)
            for i, s in enumerate(spans):
                if s["kana"] == wk or want in s["kana"] or wk in s["kana"]:
                    forced.add(i)
    return bad, forced, spans


def predicted_total_sec(text):
    import joblib
    import pandas as pd
    from pitch_transfer import predict
    md = os.path.join(AC, "dataset", "prosody_model")
    vocab = json.load(open(os.path.join(md, "vocab.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(md, "meta.json"), encoding="utf-8"))
    dur = joblib.load(os.path.join(md, "dur.joblib"))
    f0m = joblib.load(os.path.join(md, "f0.joblib"))
    spk = pd.read_parquet(os.path.join(AC, "dataset", "speakers.parquet"))
    preds, total = predict(pt2.phones_from_text(text), vocab, meta, dur, f0m, spk, TARGET_SPK)
    cal = meta["calibration"]
    return max(cal["slope"] * total + cal["intercept_ms"], 500.0) / 1000.0


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    files = [f for ext in EXTS for f in glob.glob(os.path.join(INBOX, f"*{ext}"))]
    files = sorted(set(f for f in files
                       if os.path.dirname(os.path.abspath(f)) == os.path.abspath(INBOX)))
    only = None
    for i, a in enumerate(sys.argv):
        if a == "--only" and i + 1 < len(sys.argv):
            only = sys.argv[i + 1]
    if only:
        files = [f for f in files if only in os.path.basename(f)]
        if not files:
            print(f"--only {only} 没有匹配到任何音频")
            return
    if not files:
        print(f"没有找到音频。请把 wav/mp3/m4a/flac 放到：{INBOX}")
        return

    sys.path.insert(0, SEEDVC)
    cwd = os.getcwd()
    os.chdir(SEEDVC)
    import argparse as ap2
    import torch
    import zlib
    import inference_v2 as iv2

    ns = ap2.Namespace(
        diffusion_steps=25, length_adjust=1.0,
        intelligibility_cfg_rate=0.9, similarity_cfg_rate=0.7,
        top_p=0.9, temperature=1.0, repetition_penalty=1.0,
        convert_style=False, anonymization_only=False, compile=False,
        cfm_checkpoint_path=None, ar_checkpoint_path=None,
    )

    for src in files:
        base = os.path.splitext(os.path.basename(src))[0]
        print(f"\n=== {base} ===")
        raw = os.path.abspath(to_mono16k(src, os.path.join(OUT, f"{base}_raw.wav")))

        txt_path = os.path.splitext(src)[0] + ".txt"
        if os.path.exists(txt_path):
            text = open(txt_path, encoding="utf-8").read().strip()
            src_text = "txt"
        else:
            aw = asr_words([raw], os.path.join(WORK, f"{base}_asr.json"))
            text = list(aw.values())[0]["text"] if aw else ""
            src_text = "asr"
        print(f"  文本（{src_text}）：{text}")

        # Without a reference transcript there is nothing to compare against: the target
        # text IS the ASR hypothesis, so "target morae vs heard morae" becomes ASR
        # against itself and can only ever report 0 errors. 箸.wav was transcribed as
        # 「かっしー」 and still scored 目标4 / 识别4 / 差异0处 -- a vacuous pass on a
        # wrong reading. Any analysis built on that text is meaningless, so it is
        # suppressed rather than reported as success.
        ref_from_asr = (src_text == "asr")
        if ref_from_asr:
            print("  [warn] 没有 .txt 参考文本：目标文本取自 ASR，自动读错检测/时长/重音"
                  "都会变成「自己跟自己比」，已停用。请给音频配同名 .txt。")

        aw = asr_words([raw], os.path.join(WORK, f"{base}_asr2.json"))
        words = list(aw.values())[0]["words"] if aw else []
        _, errors, tgt, act = detect(text, words)

        fix_path = os.path.splitext(src)[0] + ".fix.txt"
        forced_lines = (open(fix_path, encoding="utf-8").read().splitlines()
                        if os.path.exists(fix_path) else None)
        bad_auto, bad_forced, spans = bad_tokens(text, errors, forced_lines)
        if ref_from_asr:
            bad_auto = set()          # circular comparison cannot justify a repair
        bad = bad_auto | bad_forced
        print(f"  モーラ 目标{len(tgt)} / 识别{len(act)}，差异{len(errors)} 处；"
              f"待修复 {len(bad)} 个词（{'人工指定' if forced_lines else '自动判定'}）："
              f"{[spans[i]['kana'] for i in sorted(bad)]}")

        # ARCHITECTURE (2026-12-14): TTS is a REFERENCE tool only, never a repair source.
        # The old flow transcribed with ASR, synthesised TTS, then grafted TTS audio into
        # the recording -- which imports ASR's mistakes and replaces the learner's own
        # articulation. Repair is now a direct acoustic transformation of the original
        # (PSOLA), and TTS is produced only when explicitly asked for as a comparison.
        with_tts_ref = "--with-tts-reference" in sys.argv
        tts_wav = None
        twords = []
        if with_tts_ref:
            tts_wav = os.path.abspath(synth_tts(text, os.path.join(WORK, f"{base}_tts.wav")))
            taw = asr_words([tts_wav], os.path.join(WORK, f"{base}_tts_asr.json"))
            twords = list(taw.values())[0]["words"] if taw else []
            print("  [ref] 已生成 TTS 参考音（仅作对照，不参与修复）")
        else:
            print("  [ref] 未生成 TTS 参考音（默认关闭；需要对照时加 --with-tts-reference）")

        variants = {"keep": raw}
        repair_info = []
        if with_tts_ref and bad and twords:
            l_sp = pt2.align_words_to_tokens(words, spans)
            t_sp = pt2.align_words_to_tokens(twords, spans)
            if l_sp and t_sp:
                l_t = [[s[0], s[1], spans[i]["kana"]] for i, s in enumerate(l_sp)]
                t_t = [[s[0], s[1], spans[i]["kana"]] for i, s in enumerate(t_sp)]
                rp = os.path.abspath(os.path.join(WORK, f"{base}_repair.wav"))
                rp, repair_info = repair_words(raw, l_t, tts_wav, t_t, bad, rp)
                variants["repair"] = rp
        elif bad and not with_tts_ref:
            print("  [skip] 检出错误但默认不用 TTS 修复（改为直接声学变换）")

        do_tempo = "--tempo" in sys.argv
        alpha = None
        for i, a in enumerate(sys.argv):
            if a == "--alpha" and i + 1 < len(sys.argv):
                try:
                    alpha = float(sys.argv[i + 1])
                except ValueError:
                    alpha = None
        target_sec = predicted_total_sec(text)
        if alpha is not None:
            print(f"  [tempo] alpha={alpha}（按对数插值向 {target_sec:.2f}s 靠近）")
        elif do_tempo:
            print(f"  [tempo] 完全归一到 {target_sec:.2f}s")
        else:
            print("  [tempo] 保持你的语速（默认）")
        print(f"  目标时长（韵律模型，{TARGET_SPK}）={target_sec:.2f}s")

        # --- direct acoustic repair of the learner's OWN audio (no TTS, no ASR round-trip)
        # Three-tier routing, same as sentence_standard: known JVS sentence -> native median
        # template; otherwise the BiGRU sequence standard; a short isolated word is refused
        # (its accent is a dictionary question). Engine is the approved WORLD + offset; an
        # earlier revision printed "WORLD" while actually calling PSOLA.
        try:
            from sentence_repair import repair as _sr
            _dbp = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
            _db = np.load(_dbp, allow_pickle=True)
            _utt = base if base in _db.files else None
            if ref_from_asr:
                print("  [fixed] 跳过：无参考文本（只有 ASR 结果时修复会是循环论证）")
            elif _utt is None and not text:
                print("  [fixed] 跳过：没有可用文本")
            else:
                fixed = os.path.join(OUT, f"{base}_fixed.wav")
                try:
                    info = _sr(raw, _utt, fixed, engine="world", mode="offset",
                               tempo_native=True, text=text)
                except SystemExit as e:
                    print(f"  [fixed] 跳过：{e}")
                    info = None
                if info:
                    print(f"  [fixed] WORLD 直接修正（{info.get('source','?')}）："
                          f"轮廓 {info['r_before']:+.3f} -> {info['r_after']:+.3f}"
                          f"（音色=你的原声）")
                    _tp = info.get("tempo") or {}
                    if _tp:
                        print(f"  [fixed] 语速 {_tp['ratio_before']:.2f}x -> 压缩 "
                              f"{_tp['applied']:.3f}x，{_tp['after_s']:.2f}s"
                              f"（目标 {_tp['native_s']:.2f}s，强度 {_tp['strength']:.2f}）")
        except Exception as e:  # noqa: BLE001
            print(f"  [fixed] 失败 {type(e).__name__}: {e}")

        # --- reference outputs (timbre conversion) are OPT-IN only ---------------------
        if with_tts_ref:
            for mode in ("keep", "repair", "tts"):
                if mode not in variants:
                    continue
                torch.manual_seed(1234 + (zlib.crc32(f"{base}_{mode}".encode()) % 10000))
                audio = iv2.convert_voice_v2(variants[mode], raw, ns)
                if audio is None:
                    print(f"  [fail] {mode}")
                    continue
                sr, wav = audio
                out = os.path.join(OUT, f"{base}_ref_{mode}.wav")
                sf.write(out, wav, sr)
                r = 1.0
                if alpha is not None:
                    subprocess.run([sys.executable, os.path.join(SCRIPTS, "tempo_alpha.py"),
                                    "--wav", out, "--native-sec", f"{target_sec:.3f}",
                                    "--alpha", f"{alpha:.3f}", "--out", out],
                                   check=False, capture_output=True, text=True)
                elif do_tempo:
                    r = tempo_normalize(out, target_sec)
                d = sf.info(out).duration
                print(f"  [ref] {mode:7} {d:.2f}s  tempo x{r:.2f}")
        os.chdir(cwd)

        L = [f"# {base}", f"文本（{src_text}）：{text}", ""]
        if ref_from_asr:
            L += ["⚠ 没有 .txt 参考文本。目标文本取自 ASR，因此「目标」与「识别」同源，",
                  "   读错检测 / 时长 / 重音全部无法判定（不是「没问题」，是「没法判」）。",
                  "   请给音频配同名 .txt 后重跑。", ""]
        L.append(f"目标モーラ {len(tgt)} / 识别 {len(act)}，差异 {len(errors)} 处")
        L.append("")
        if not ref_from_asr:
            for e in errors:
                L.append(f"  [{e['type']:8}] 期望「{e['expected'] or '-'}」 "
                         f"实际「{e['heard'] or '-'}」 @ {e['time'][0]}-{e['time'][1]}s")
        L += ["", "修复的词："]
        for i in sorted(bad):
            L.append(f"  - {spans[i]['kana']}")
        if repair_info:
            L += ["", "替换详情（精确铺满，无叠音）："]
            for r in repair_info:
                L.append(f"  - {r['kana']:10} 区间 {r['span']}s  {r['n_samples'] if 'n_samples' in r else ''}")
        L += ["", f"目标时长 {target_sec:.2f}s（{'已按此归一' if do_tempo else '默认不归一，保留你的语速'}）",
              "", "输出：",
              "  _raw     你的原声（归一化后，未改动音高）",
              "  _fixed   只改音高与语速，音色/咬字仍是你的（WORLD + atempo）"]
        if with_tts_ref:
            L += ["  _ref_*   对照用（TTS 参考音与换声，不参与修复；--with-tts-reference）"]
        # Diagnostics run LAST, after every expensive stage. A failure here must not
        # throw away the whole report, so each is isolated and always yields lines.
        if ref_from_asr:
            acc_lines = ["", "  重音：未判定（无参考文本）"]
            mora_lines = ["  モーラ时长：未判定（无参考文本）"]
        else:
            try:
                from accent_report import utterance_lines as accent_lines
                acc_lines = [""] + list(accent_lines(raw, text))
            except Exception as e:  # noqa: BLE001
                acc_lines = ["", f"  重音：分析失败（{type(e).__name__}: {e}）"]
            try:
                sess = load_session()
                mora_lines, mora_flag, mora_stats = analyze_mora(raw, text, session=sess)
                # fold this take's own median mora length into its register's baseline
                # so later (especially shorter) utterances have a stable reference
                if mora_stats:
                    update_session(mora_stats["med_meas"], mora_stats["n_morae"])
            except Exception as e:  # noqa: BLE001
                mora_lines = [f"  モーラ时长：分析失败（{type(e).__name__}: {e}）"]
        open(os.path.join(OUT, f"{base}_report.txt"), "w", encoding="utf-8").write(
            "\n".join(L + acc_lines + [""] + mora_lines) + "\n")
        print(f"  report -> {base}_report.txt")

    print(f"\n完成 -> {OUT}")


if __name__ == "__main__":
    main()
