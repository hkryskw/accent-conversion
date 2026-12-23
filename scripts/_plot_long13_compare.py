import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE = "/mnt/d/自研模型/accent-conversion/samples/long1"
d = np.load(os.path.join(BASE, "_long13_diag.npz"), allow_pickle=True)
t = d["t"]
orig = d["original"]
tgt = d["target"]
ps = d["psola"]
wo = d["world"]

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharey=True)
for ax, sl, title in [(axes[0], slice(0, 72), "sentence 1 (morae 0-71)"),
                      (axes[1], slice(72, 106), "sentence 2 (morae 72-105)")]:
    ax.plot(t[sl], orig[sl], "o-", color="0.6", ms=3, label="original")
    ax.plot(t[sl], tgt[sl], "k--", lw=1.5, label="target (BiGRU)")
    ax.plot(t[sl], ps[sl], "s-", color="tab:blue", ms=3, label="PSOLA (current)")
    ax.plot(t[sl], wo[sl], "^-", color="tab:red", ms=3, label="WORLD (current)")
    ax.set_title(title)
    ax.set_ylabel("st (mean-centred)")
    ax.grid(alpha=0.3)
axes[1].set_xlabel("time (s)")
axes[0].legend(loc="upper right", ncol=2, fontsize=8)
fig.suptitle("long13 (26.26 s) per-mora contour: original vs target vs PSOLA vs WORLD "
             "(strength 0.6 / cap 2.5)", fontsize=11)
fig.tight_layout()
out = os.path.join(BASE, "long13_psola_vs_world_current.png")
fig.savefig(out, dpi=110)
print("saved", out)
