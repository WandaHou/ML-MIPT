# Data-scaling figures

Self-contained folder to regenerate the two data-scaling figures from the stored
results — no GPU, no raw data, only `numpy` + `matplotlib`.

## Contents

- `plot_scaling.ipynb` — run all cells to produce both figures (and print the table)
- `plot_scaling.py` — identical logic as a script (`python3 plot_scaling.py`)
- `results/*.json` — one file per trained cell `g_t{θ}_f{frac}_s{seed}`, each with the
  final fp32 bounds and the per-epoch `ep_curve`
- `fig_negativity_vs_frac.png`, `fig_sqc_vs_frac.png` — pre-rendered output

## The two figures

- **Negativity vs training-data fraction** — certified MIE lower bound. Curves for
  θ/π = 0.20 / 0.25 / 0.30 (peak region) collapse toward 0 as data shrinks; θ/π = 0.40
  (deep unlearnable phase) stays ≈ 0 at every fraction.
- **Sqc vs training-data fraction** — entropy upper bound. Monotone: the bound loosens
  (rises) as data shrinks, and is highest for the deepest θ.

## Value protocol

Both quantities are variational bounds, so each is read at its own best epoch from
`ep_curve`: **Negativity = max over epochs**, **Sqc = min over epochs**. This keeps
the (mild, expected) end-of-run overfitting on the smallest data fractions from
contaminating the reported bound. Error bars are the larger of the fp32 standard
error and, where two seeds exist, the seed half-spread.
