#!/usr/bin/env python3
"""Text -> phone sequence + HTS context features, identical to the training set.

Validated to reproduce JVS labels exactly (see validate_labels.py), so the predictors
trained on JVS can be driven by any text.
"""
import re

import pyopenjtalk

CTX_KEYS = ("a_prev", "a_cur", "a_next", "f_mora", "f_ap", "j_pos", "j_len",
            "k_cur", "k_total", "k_phones")


def ctx_fields(ctx):
    def grab(key):
        m = re.search(rf"/{key}:([^/]+)", ctx)
        return m.group(1) if m else ""

    a = grab("A")
    a_nums = [int(x) for x in re.findall(r"-?\d+", a)] if a else []
    a3 = (a_nums + [0, 0, 0])[:3]

    f = grab("F")
    fm = re.match(r"(\d+)_(\d+)", f) if f else None
    f_mora, f_ap = (int(fm.group(1)), int(fm.group(2))) if fm else (0, 0)

    j = grab("J")
    jm = re.match(r"(\d+)_(\d+)", j) if j else None
    j_pos, j_len = (int(jm.group(1)), int(jm.group(2))) if jm else (0, 0)

    k = grab("K")
    kn = [int(x) for x in re.findall(r"\d+", k)] if k else []
    k3 = (kn + [0, 0, 0])[:3]

    return dict(a_prev=a3[0], a_cur=a3[1], a_next=a3[2], f_mora=f_mora, f_ap=f_ap,
                j_pos=j_pos, j_len=j_len, k_cur=k3[0], k_total=k3[1], k_phones=k3[2])


def phones_from_text(text):
    """Returns a list of dicts, one per phone, with the training-time feature fields."""
    labels = pyopenjtalk.extract_fullcontext(text)
    phones = []
    for i, lb in enumerate(labels):
        m = re.search(r"\^[^-]*-([^+]+)\+", lb)
        ph = m.group(1) if m else "?"
        rec = {"phone": ph, "idx": i}
        rec.update(ctx_fields(lb))
        rec["is_pause"] = ph in ("sil", "pau")
        phones.append(rec)
    n = max(len(phones) - 1, 1)
    for i, rec in enumerate(phones):
        rec["pos_rel"] = i / n
    return phones


if __name__ == "__main__":
    import sys
    txt = sys.argv[1] if len(sys.argv) > 1 else "また、東寺のように、五大明王と呼ばれる。"
    ps = phones_from_text(txt)
    print(f"n_phones={len(ps)}")
    for p in ps[:10]:
        print(p)
