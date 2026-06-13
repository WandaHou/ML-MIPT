# Scalability / sample-complexity study (2D two-probe agent)

Quantifies **how much training data the transformer agent needs** to certify
measurement-induced entanglement, by training on nested subsets of the data and
reading out variational bounds on a fixed test set.

## The idea

Both read-outs use the learned model **only to choose a measurement/witness**,
then evaluate it on the experimental shadows — so they are rigorous bounds:

| Read-out | Meaning | Direction as data shrinks |
|----------|---------|---------------------------|
| **Negativity** | certified **lower bound** on true MIE (witness = neg-eigenspace of model's ρ_C^{T₂}, evaluated on shadow ρ_S) | collapses ↓ |
| **Sqc** = −tr(ρ_S log ρ_C) | **upper bound** on true post-measurement entropy (Klein) | rises ↑ |

The *rate* the bound-gap opens vs training fraction is the data-efficiency
signature of the learnability transition, and is expected to differ across the
three θ regimes.

## Locked design decisions

- **Train to convergence** (early-stop on a fixed val split), *not* fixed epochs —
  so the curve isolates sample complexity, not training duration.
- **Fixed test + fixed val; nested train prefixes** — differences in the
  negativity bound are pure witness-quality, not test-set noise.
- **d = 5 only, 3 seeds**, fractions {1, ½, ¼, ⅛, 1/16} → 3 θ × 5 × 3 = **45 runs**.
- Witness uses **`eigh`** (ρ^{T₂} is Hermitian) for an exactly orthonormal
  projector — matters where the certified negativity is small.

## Files

- `run_scalability.py` — driver. `Config` at top; `run(cfg)` does one θ. Reuses
  `../TFM.py` and `../utils.py`. Saves full per-sample test tensors of
  Neg/Sqc/Sa per `(fraction, seed)` under `results/bounds/`.
- `smoke_test.py` — CPU/GPU scaffolding test on fabricated schema-faithful data
  (no real data needed). `KEEP_SMOKE=1` keeps outputs.
- `analyze.py` — aggregates seeds → learning-curve figure + summary CSV.

## Expected data layout

```
../data/theta{idx}/all_prepseq_theta={idx}.pt      # (M, 34)  int  in {-1,0,1}
../data/theta{idx}/all_shadow_state_theta={idx}.pt # (M, 4)   complex
../data/theta{idx}/all_rhoS_theta={idx}.pt         # (M, 4,4) complex
```
Requires `M ≥ test_size + val_size + full_train_size` (default 1M + 1M + 78M = 80M).

## Run (remote H200)

```bash
# smoke test (no real data):
ssh edencode 'edencode run --profile dev -- bash -c \
  "cd ~/ML-MIPT/2d/two_probes/training/scalability && python3 -u smoke_test.py"'

# real sweep (after data is in place; edit Config.theta sweep in __main__):
ssh edencode "nohup edencode run --profile dev -- bash -c \
  'cd ~/ML-MIPT/2d/two_probes/training/scalability && python3 -u run_scalability.py' \
  > ~/scalability.log 2>&1 &"

# figures:
python3 analyze.py --results results --out figs
```
