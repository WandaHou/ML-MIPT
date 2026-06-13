"""Round-2 head-to-head: winner (c4_long) vs baseline (c0_long).
Sqc & Neg vs samples-seen and vs wall-time. Quantifies the paradigm speedup.
  python3 r2_compare.py
"""
import os, torch
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = {}
for name in ["c4_long", "c0_long"]:
    p = f"search_results/{name}.pt"
    if os.path.exists(p):
        runs[name] = torch.load(p, weights_only=False)
print("loaded:", list(runs))

lab = {"c4_long": "winner (12L/256d/8h/FFN4/silu+AdamW/cosine)", "c0_long": "baseline (orig 36L/96d/48h Adam const)"}
col = {"c4_long": "C2", "c0_long": "C3"}
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
for name, d in runs.items():
    tr = d["traj"]
    samp = np.array([t[1] for t in tr]) / 1e6
    wall = np.array([t[2] for t in tr]) / 60
    sqc = np.array([t[3] for t in tr])
    ax[0].plot(samp, sqc, color=col[name], label=f"{lab[name]} ({d['nparam']/1e6:.1f}M, {tr[-1][1]/tr[-1][2]:.0f} smp/s)")
    ax[1].plot(wall, sqc, color=col[name], label=lab[name])
for a, xl in zip(ax, ["samples seen (M)", "wall-time (min)"]):
    a.set_xlabel(xl); a.set_ylabel("test Sqc"); a.grid(True, ls="--", alpha=0.5); a.legend(fontsize=8)
    a.axhline(0.67, color="k", ls=":", alpha=0.6); a.text(a.get_xlim()[1]*0.5, 0.69, "Sqc where pretrained shows Neg>0", fontsize=7)
ax[0].set_title("Sqc vs samples (sample efficiency)")
ax[1].set_title("Sqc vs wall-time (compute efficiency)")
fig.suptitle("Round 2: optimal paradigm vs original (theta5, shuffled) — lower & faster = better", fontsize=13)
fig.tight_layout(); fig.savefig("search_results/r2_compare.png", dpi=140)
print("saved search_results/r2_compare.png")
for name, d in runs.items():
    tr = d["traj"]
    print(f"{name}: final {tr[-1][1]/1e6:.0f}M, {tr[-1][2]/60:.0f}min, Sqc {tr[-1][3]:.4f}, Neg {tr[-1][4]:+.4f}, {tr[-1][1]/tr[-1][2]:.0f} smp/s")
