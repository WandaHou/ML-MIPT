"""
Turn the saved per-(fraction, seed) bound tensors into the scalability figures.

For each theta regime it plots, vs training-set fraction (log2 x-axis):
  (1) Negativity  LOWER bound  -> should rise toward the true value with more data
  (2) Sqc         UPPER bound  -> should fall toward the true entropy with more data
  (3) Coherent information  I = Sa - Sqc

Points are averaged across seeds; error bars are the standard error across seeds
(falls back to the test-set SEM when only one seed is present). Run after the
sweep finishes:

    python analyze.py --results results --out figs
"""
import os
import glob
import argparse
from collections import defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_rows(results_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "bounds", "*.pt"))):
        d = torch.load(f, weights_only=False)
        b = d["bounds"]
        neg, sqc, sa = b["Neg"].double(), b["Sqc"].double(), b["Sa"].double()
        coh = sa - sqc
        n = neg.numel()
        rows.append(dict(
            theta=int(d["theta_idx"]), frac=float(d["fraction"]), seed=int(d["seed"]),
            n_train=int(d["n_train"]),
            Neg=neg.mean().item(), Neg_sem=(neg.std() / n**0.5).item(),
            Sqc=sqc.mean().item(), Sqc_sem=(sqc.std() / n**0.5).item(),
            I=coh.mean().item(), I_sem=(coh.std() / n**0.5).item(),
        ))
    return rows


def aggregate(rows, key):
    """Mean over seeds per (theta, frac); error = SEM across seeds (or test SEM if 1 seed)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["theta"], r["frac"])].append(r)
    out = defaultdict(dict)  # theta -> {frac: (mean, err)}
    for (theta, frac), rs in groups.items():
        vals = np.array([r[key] for r in rs])
        mean = vals.mean()
        if len(rs) > 1:
            err = vals.std(ddof=1) / len(rs) ** 0.5
        else:
            err = rs[0].get(f"{key}_sem", 0.0)
        out[theta][frac] = (mean, err)
    return out


def plot(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    panels = [("Neg", "Negativity (lower bound)", "certified MIE"),
              ("Sqc", "Sqc (entropy upper bound)", "model misfit"),
              ("I", "Coherent information  I = Sa - Sqc", "")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    thetas = sorted({r["theta"] for r in rows})
    cmap = plt.get_cmap("viridis", max(len(thetas), 2))

    for ax, (key, ylabel, note) in zip(axes, panels):
        agg = aggregate(rows, key)
        for ci, theta in enumerate(thetas):
            fracs = sorted(agg[theta].keys(), reverse=True)        # 1 -> 1/16
            x = np.log2(np.array(fracs))                            # 0, -1, -2, ...
            y = np.array([agg[theta][f][0] for f in fracs])
            e = np.array([agg[theta][f][1] for f in fracs])
            ax.errorbar(x, y, yerr=e, marker="o", capsize=4,
                        color=cmap(ci), label=f"θ_idx={theta}")
        ax.set_xlabel("log2(training fraction)   [0 = full, -4 = 1/16]")
        ax.set_ylabel(ylabel)
        if note:
            ax.set_title(note, fontsize=10)
        ax.grid(True, ls="--", alpha=0.5)
        ax.axhline(0, color="k", lw=1, ls="--", alpha=0.6)
        ax.legend(fontsize=9)
    fig.suptitle("Sample-complexity of the 2D agent: bounds vs training-set size", fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "scalability_bounds.png")
    fig.savefig(path, dpi=140)
    print(f"saved {path}")

    # also dump the aggregated table
    import csv
    with open(os.path.join(out_dir, "scalability_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["theta_idx", "fraction", "key", "mean", "err"])
        for key in ("Neg", "Sqc", "I"):
            agg = aggregate(rows, key)
            for theta in thetas:
                for frac in sorted(agg[theta].keys(), reverse=True):
                    m, e = agg[theta][frac]
                    w.writerow([theta, frac, key, f"{m:.6f}", f"{e:.6f}"])
    print(f"saved {os.path.join(out_dir, 'scalability_summary.csv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    rows = load_rows(a.results)
    if not rows:
        raise SystemExit(f"no bound files found under {a.results}/bounds/")
    print(f"loaded {len(rows)} runs across thetas {sorted({r['theta'] for r in rows})}")
    plot(rows, a.out)
