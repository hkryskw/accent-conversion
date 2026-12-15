#!/usr/bin/env python3
"""Explicit JSUT -> our-FastSpeech2 weight transfer.

Shape-based matching is unsafe here: dozens of tensors share the same shape, so a naive
loader would copy an attention bias into a LayerNorm. This module maps ESPnet's module
names onto ours one by one and reports exactly what was loaded and what was skipped.

Per the spec, the phoneme embedding, the speaker embedding and the pitch predictor are
deliberately NOT loaded (different vocabularies / new relative-F0 head).
"""
import torch


def _cat(t, names, key):
    return torch.cat([t[f"{n}.{key}"] for n in names], dim=0)


def build_mapping(sd):
    """Return {our_param_name: tensor} for every transferable parameter."""
    m = {}
    for bi in range(4):
        e = f"tts.encoder.encoders.{bi}"
        o = f"enc.{bi}"
        q, k, v = f"{e}.self_attn.linear_q", f"{e}.self_attn.linear_k", \
            f"{e}.self_attn.linear_v"
        if f"{q}.weight" in sd:
            m[f"{o}.attn.in_proj_weight"] = _cat(sd, [q, k, v], "weight")
            m[f"{o}.attn.in_proj_bias"] = _cat(sd, [q, k, v], "bias")
        if f"{e}.self_attn.linear_out.weight" in sd:
            m[f"{o}.attn.out_proj.weight"] = sd[f"{e}.self_attn.linear_out.weight"]
            m[f"{o}.attn.out_proj.bias"] = sd[f"{e}.self_attn.linear_out.bias"]
        for j, nm in ((0, "norm1"), (1, "norm2"), (2, "norm3")):
            for p in ("weight", "bias"):
                key = f"{e}.{nm}.{p}"
                if key in sd:
                    m[f"{o}.n{j+1}.{p}"] = sd[key]
        for ci, dst in ((0, "conv.0"), (2, "conv.2")):
            for p in ("weight", "bias"):
                key = f"{e}.conv.{ci}.{p}"
                if key in sd:
                    m[f"{o}.{dst}.{p}"] = sd[key]
        for src, dst in (("w_1", "ffn.0"), ("w_2", "ffn.3")):
            for p in ("weight", "bias"):
                key = f"{e}.feed_forward.{src}.{p}"
                if key in sd:
                    m[f"{o}.{dst}.{p}"] = sd[key]

    for bi in range(4):
        d = f"tts.decoder.decoders.{bi}"
        o = f"dec.{bi}"
        q, k, v = f"{d}.self_attn.linear_q", f"{d}.self_attn.linear_k", \
            f"{d}.self_attn.linear_v"
        if f"{q}.weight" in sd:
            m[f"{o}.attn.in_proj_weight"] = _cat(sd, [q, k, v], "weight")
            m[f"{o}.attn.in_proj_bias"] = _cat(sd, [q, k, v], "bias")
        if f"{d}.self_attn.linear_out.weight" in sd:
            m[f"{o}.attn.out_proj.weight"] = sd[f"{d}.self_attn.linear_out.weight"]
            m[f"{o}.attn.out_proj.bias"] = sd[f"{d}.self_attn.linear_out.bias"]
        for j, nm in ((0, "norm1"), (1, "norm2"), (2, "norm3")):
            for p in ("weight", "bias"):
                key = f"{d}.{nm}.{p}"
                if key in sd:
                    m[f"{o}.n{j+1}.{p}"] = sd[key]
        for ci, dst in ((0, "conv.0"), (2, "conv.2")):
            for p in ("weight", "bias"):
                key = f"{d}.conv.{ci}.{p}"
                if key in sd:
                    m[f"{o}.{dst}.{p}"] = sd[key]
        for src, dst in (("w_1", "ffn.0"), ("w_2", "ffn.3")):
            for p in ("weight", "bias"):
                key = f"{d}.feed_forward.{src}.{p}"
                if key in sd:
                    m[f"{o}.{dst}.{p}"] = sd[key]

    if "tts.feat_out.weight" in sd:
        m["mel_out.weight"] = sd["tts.feat_out.weight"]
        m["mel_out.bias"] = sd["tts.feat_out.bias"]
    for i in range(10):
        key = f"tts.postnet.postnet.{i}.weight"
        if key in sd:
            m[f"postnet.net.{i}.weight"] = sd[key]
            m[f"postnet.net.{i}.bias"] = sd[f"tts.postnet.postnet.{i}.bias"]
    return m


def load_jsut(model, ckpt_path, verbose=True):
    raw = torch.load(ckpt_path, map_location="cpu")
    sd = raw.get("model", raw)
    mapping = build_mapping(sd)
    own = model.state_dict()
    loaded, skipped = [], []
    new = {}
    for k, v in mapping.items():
        if k in own and own[k].shape == v.shape:
            new[k] = v
            loaded.append(k)
        else:
            skipped.append((k, tuple(v.shape),
                            tuple(own[k].shape) if k in own else "absent"))
    model.load_state_dict(new, strict=False)
    if verbose:
        print(f"JSUT init: loaded {len(loaded)}/{len(own)} tensors, skipped {len(skipped)}")
        for s in skipped[:8]:
            print(f"  skip {s[0]} jsut{list(s[1])} vs ours{list(s[2]) if s[2] != 'absent' else 'absent'}")
        print("  re-initialised on purpose: phoneme_emb, spk_emb, duration/pitch heads")
    return len(loaded), len(own)
