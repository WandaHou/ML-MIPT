"""Analyze the training-paradigm search: load search_results/*.pt, plot Sqc & Neg
vs samples-seen and vs wall-time for all configs, and print a ranking table.
  python3 plot_search.py
"""
import os, glob, csv
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = {}
for f in sorted(glob.glob("search_results/*.pt")):
    name = os.path.basename(f)[:-3]
    if name == "smoke":
        continue
    d = torch.load(f, weights_only=False)
    if d.get("traj"):
        runs[name] = d
print(f"configs: {list(runs)}")


def interp_at(traj, x_samples, col):
    xs = np.array([t[1] for t in traj]); ys = np.array([t[col] for t in traj])
    if x_samples > xs.max():
        return ys[-1]
    return float(np.interp(x_samples, xs, ys))


fig, ax = plt.subplots(1, 2, figsize=(15, 6))
for name, d in runs.items():
    tr = d["traj"]
    samp = np.array([t[1] for t in tr]) / 1e6
    wall = np.array([t[2] for t in tr]) / 60
    sqc = np.array([t[3] for t in tr])
    lab = f"{name} ({d['nparam']/1e6:.1f}M)"
    ax[0].plot(samp, sqc, marker=".", label=lab)
    ax[1].plot(wall, sqc, marker=".", label=lab)
ax[0].set_xlabel("samples seen (M)"); ax[0].set_ylabel("test Sqc"); ax[0].set_title("Sqc vs samples (sample efficiency)")
ax[1].set_xlabel("wall-time (min)"); ax[1].set_ylabel("test Sqc"); ax[1].set_title("Sqc vs wall-time")
for a in ax:
    a.grid(True, ls="--", alpha=0.5); a.legend(fontsize=8)
fig.suptitle("Training-paradigm search (theta5, shuffled) — lower Sqc faster = better", fontsize=13)
fig.tight_layout(); fig.savefig("search_results/search_sqc.png", dpi=140)
print("saved search_results/search_sqc.png")

# ranking table
print(f"\n{'config':12s} {'params':>8s} {'smp/s':>7s} {'Sqc@5M':>8s} {'Sqc@10M':>8s} {'Sqc@final':>10s} {'Neg@final':>10s}")
rows = []
for name, d in sorted(runs.items()):
    tr = d["traj"]; np_ = d["nparam"]
    sps = tr[-1][1] / tr[-1][2]
    s5 = interp_at(tr, 5e6, 3); s10 = interp_at(tr, 10e6, 3)
    sf = tr[-1][3]; nf = tr[-1][4]
    print(f"{name:12s} {np_/1e6:7.1f}M {sps:7.0f} {s5:8.4f} {s10:8.4f} {sf:10.4f} {nf:+10.4f}")
    rows.append([name, np_, f"{sps:.0f}", f"{s5:.4f}", f"{s10:.4f}", f"{sf:.4f}", f"{nf:.4f}"])
with open("search_results/search_ranking.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["config", "params", "smp_per_s", "Sqc@5M", "Sqc@10M", "Sqc_final", "Neg_final"])
    w.writerows(rows)
print("saved search_results/search_ranking.csv")
