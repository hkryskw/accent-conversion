import ast
import os
import sys

ROOTS = [
    "/mnt/d/自研模型/seed-vc/modules/v2",
    "/mnt/d/自研模型/seed-vc/modules/astral_quantization",
    "/mnt/d/自研模型/seed-vc/modules/bigvgan",
    "/mnt/d/自研模型/seed-vc/modules/campplus",
]
FILES = [
    "/mnt/d/自研模型/seed-vc/modules/audio.py",
    "/mnt/d/自研模型/seed-vc/modules/commons.py",
    "/mnt/d/自研模型/seed-vc/modules/length_regulator.py",
]

stdlib = set(sys.stdlib_module_names)
local = {"modules", "data", "hf_utils", "optimizers", "configs", "utils"}

found = {}
for root in ROOTS:
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.endswith(".py"):
                FILES.append(os.path.join(dirpath, n))

for f in FILES:
    try:
        tree = ast.parse(open(f, encoding="utf-8").read())
    except Exception as e:
        print("PARSE_FAIL", f, e)
        continue
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [node.module]
        for m in mods:
            top = m.split(".")[0]
            if top in stdlib or top in local:
                continue
            found.setdefault(top, set()).add(os.path.basename(f))

print("THIRD_PARTY:", sorted(found))
for k in sorted(found):
    print(f"  {k}: {sorted(found[k])[:6]}")
