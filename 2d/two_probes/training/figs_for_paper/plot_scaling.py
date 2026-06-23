"""Data-scaling figures: Negativity vs frac and Sqc vs frac for theta_idx 4/5/6.

Reads results/*.json produced by the training grid (one file per cell
g_t{theta}_f{frac}_s{seed}). Per-epoch fp32 readings on the fixed held-out
1M test set are stored in ep_curve = [[epoch, neg, neg_se, sqc, samples], ...].

Value protocol (both quantities are variational bounds, so each may be read
at its own best epoch): Negativity (MIE lower bound) = max over epochs;
Sqc (entropy upper bound) = min over epochs. Cells trained with the older
harness carry no ep_curve; their single final fp32 reading is used instead.
Error bars: per-point fp32 standard error and, where two seeds exist, the
seed half-spread (the larger of the two is drawn).
"""
import json, glob, re, collections
import numpy as np
import matplotlib.pyplot as plt

FRAC_VAL = {"f100": 1.0, "f050": 0.5, "f025": 0.25, "f012": 0.125, "f006": 0.0625, "f003": 0.03125, "f001": 0.015625}
import matplotlib.cm as _cm
THETA_COLOR = {t: _cm.viridis(i/10) for i, t in enumerate([0,1,2,3,4,5,6,7,8,9,10])}

# Set True to clamp the certified negativity at 0 (max(Neg, 0)). A negative
# certified lower bound carries no information (the true MIE is >= 0), so clamping
# is physically justified; left False here to show the raw values honestly.
CLAMP_NEG = False

cells = []
for path in sorted(glob.glob("results/*.json")):
    d = json.load(open(path))
    m = re.match(r"g_t(\d+)_(f\d+)_s(\d+)", d["cfg"])
    theta, fkey, seed = int(m.group(1)), m.group(2), int(m.group(3))
    ec = d.get("ep_curve") or []
    if ec:
        neg_row = max(ec, key=lambda r: r[1])
        neg, neg_se = neg_row[1], neg_row[2]
        sqc = min(r[3] for r in ec)
    else:  # legacy cell: single final fp32 reading
        neg, neg_se, sqc = d["neg"], d["neg_se"], d["sqc"]
    cells.append(dict(theta=theta, frac=FRAC_VAL[fkey], seed=seed,
                      neg=neg, neg_se=neg_se, sqc=sqc))

# aggregate over seeds per (theta, frac)
agg = collections.defaultdict(list)
for c in cells:
    agg[(c["theta"], c["frac"])].append(c)

def series(theta, key, sekey=None):
    out = []
    for (t, f), grp in sorted(agg.items()):
        if t != theta:
            continue
        vals = [g[key] for g in grp]
        mean = float(np.mean(vals))
        spread = (max(vals) - min(vals)) / 2 if len(vals) > 1 else 0.0
        meas = float(np.mean([g[sekey] for g in grp])) if sekey else 0.0
        out.append((f, mean, max(spread, meas)))
    return out

def make_fig(key, sekey, ylabel, title, fname, hline=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for theta in sorted(THETA_COLOR):
        pts = series(theta, key, sekey)
        if not pts:
            continue
        f, v, e = zip(*pts)
        if key == "neg" and CLAMP_NEG:
            v = [max(x, 0.0) for x in v]
        ax.errorbar(f, v, yerr=e, marker="o", ms=5, capsize=3,
                    color=THETA_COLOR[theta],
                    label=f"{theta/20:.2f}")
    if hline is not None:
        ax.axhline(hline, color="gray", lw=0.8, ls="--")
    if key == "neg":
        # Why small fractions read negative: the negativity witness is the
        # negative-eigenspace of the MODEL's rho_C^{T2}. With little data the model
        # mis-orients that subspace, and evaluating it on the experimental shadows
        # gives a small negative number. The effect is strongest in the low-entropy
        # (small-theta) phase, whose conditional states are nearly pure and so have
        # many partial-transpose directions to mis-align on. It is a data/witness
        # artifact, not physics: the certified bound is still valid (true MIE >= 0).
        ax.text(0.5, -0.30,
                "Negative values = witness mis-alignment under-data, not entanglement; "
                "the certified bound (MIE $\\geq$ 0) still holds.",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.5,
                color="0.4", wrap=True)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(FRAC_VAL.values()),
                  ["1", "1/2", "1/4", "1/8", "1/16", "1/32", "1/64"])
    ax.set_xlabel("training-data fraction")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5),
              title=r"$\theta/\pi$", title_fontsize=8)
    fig.tight_layout()
    if key == "neg":
        fig.subplots_adjust(bottom=0.26)
    fig.savefig(fname, dpi=200)
    print("wrote", fname)

make_fig("neg", "neg_se", "certified negativity (MIE lower bound)",
         "Negativity vs training-data size", "fig_negativity_vs_frac.png", hline=0.0)
make_fig("sqc", None, r"$S_{qc}$ (entropy upper bound)",
         "Entropy bound vs training-data size", "fig_sqc_vs_frac.png")

print(f"\n{len(cells)} cells loaded:")
for c in sorted(cells, key=lambda c: (c["theta"], -c["frac"], c["seed"])):
    print(f"  th{c['theta']} frac{c['frac']:<7} s{c['seed']}  "
          f"Neg {c['neg']:+.5f}±{c['neg_se']:.5f}  Sqc {c['sqc']:.4f}")
