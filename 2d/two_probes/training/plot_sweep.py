"""Assemble the pretrained-model results into negativity / Sqc / I vs theta curves.
Plots whatever results_pretrained/pretrained_theta=*.pt are available (incremental).
  python3 plot_sweep.py
"""
import os, csv
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

thetas = np.linspace(0, np.pi / 2, 11)
res = {}
for t in range(11):
    p = f"results_pretrained/pretrained_theta={t}.pt"
    if os.path.exists(p):
        res[t] = torch.load(p, weights_only=False)

ts = sorted(res.keys())
print(f"have thetas: {ts}")
x = np.array([thetas[t] for t in ts])
sem = lambda a: (a.std() / a.numel() ** 0.5).item()
neg = np.array([res[t]["Neg"].mean().item() for t in ts])
neg_e = np.array([sem(res[t]["Neg"]) for t in ts])
sqc = np.array([res[t]["Sqc"].mean().item() for t in ts])
sqc_e = np.array([sem(res[t]["Sqc"]) for t in ts])
sa = np.array([res[t]["Sa"].mean().item() for t in ts])
I = np.array([(res[t]["Sa"] - res[t]["Sqc"]).mean().item() for t in ts])

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
ax[0].errorbar(x, neg, yerr=neg_e, marker="o", capsize=4, color="C3")
ax[0].set_title("Negativity (lower bound) vs θ"); ax[0].set_ylabel("Negativity")
ax[1].errorbar(x, sqc, yerr=sqc_e, marker="s", capsize=4, color="C0")
ax[1].set_title("Sqc / QC-entropy vs θ"); ax[1].set_ylabel("Sqc")
ax[2].plot(x, I, marker="^", color="C2")
ax[2].set_title("Coherent info  I = Sa − Sqc  vs θ"); ax[2].set_ylabel("I")
for a in ax:
    a.set_xlabel("θ  (0 → π/2)"); a.grid(True, ls="--", alpha=0.5); a.axhline(0, color="k", lw=1, ls="--", alpha=0.6)
fig.suptitle("Pretrained 20-epoch models — physical observables vs θ (d=5)", fontsize=13)
fig.tight_layout()
os.makedirs("results_pretrained", exist_ok=True)
fig.savefig("results_pretrained/sweep_vs_theta.png", dpi=140)
print("saved results_pretrained/sweep_vs_theta.png")

with open("results_pretrained/sweep_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["theta_idx", "theta", "Neg", "Neg_sem", "Sqc", "Sa", "I"])
    for i, t in enumerate(ts):
        w.writerow([t, f"{thetas[t]:.4f}", f"{neg[i]:.5f}", f"{neg_e[i]:.5f}",
                    f"{sqc[i]:.5f}", f"{sa[i]:.5f}", f"{I[i]:.5f}"])
print("saved results_pretrained/sweep_summary.csv")
for i, t in enumerate(ts):
    print(f"  θ_idx={t:2d} θ={thetas[t]:.3f} | Neg={neg[i]:+.4f}±{neg_e[i]:.4f} | Sqc={sqc[i]:.4f} | I={I[i]:+.4f}")
