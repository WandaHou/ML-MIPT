# 2D two-probe — training & data-scaling

Transformer "agent" that learns to certify measurement-induced entanglement (MIE)
from the experimental classical-shadow data of the 6×6 cluster-state experiment.
The model is used **only to pick a measurement/witness**; the two read-outs are then
evaluated on the experimental shadows, so both are rigorous variational bounds:

| Read-out | Meaning | |
|----------|---------|--|
| **Negativity** | certified **lower bound** on the true MIE (witness = negative-eigenspace of the model's ρ_C^{T₂}, applied to the shadow ρ_S) | positive ⟹ entanglement detected |
| **Sqc** = −tr(ρ_S log ρ_C) | **upper bound** on the post-measurement entropy (Klein's inequality) | |

Shared modules used by everything here: `TFM.py` (model + d-dependent light-cone
mask) and `utils.py` (the eig-based `Neg` / `bSqc` / `Sa` metrics). `requirements.txt`
lists the Python deps. **Data is not in this repo** (78M-sample pools per θ are large);
see the dataset link in the [root README](../../../README.md) and the preprocessing
scripts below.

---

## Two training paradigms

This folder contains two self-consistent ways to train the agent. They share the
model and metrics; they differ in the training loop and what is logged.

### 1. Paper paradigm (reproduces the published results)

The original notebook-driven pipeline used for the paper.

| File | Role |
|------|------|
| `post_process_d=3,4,5.ipynb`, `post_process_d=6.ipynb` | turn the raw two-probe measurement records into the training tensors (`all_prepseq` / `all_shadow_state` / `all_rhoS`), with the 24 ancilla post-selection cuts |
| `train_models.ipynb` | train one model per θ for **20 epochs** at constant lr 1e-4 (Adam), the configuration behind the paper's numbers |
| `read_record.ipynb`, `test_models.ipynb`, `test_neg_sensi.ipynb`, `seperate_rhoC.ipynb` | inspect training records, evaluate saved models, negativity sensitivity checks |
| `save/models/model_d5_theta_idx{0..10}_epoch0019_step0019.pt` | the 20-epoch trained models for all 11 θ (load cleanly, used as the reference) |

### 2. Data-scaling paradigm (sample-complexity study)

A scriptable, resumable harness that quantifies **how the two bounds tighten with
training-data size**. Trains each (θ, fraction, seed) on a nested prefix of the pool
and reads the bounds on a fixed held-out 1M test set.

| File | Role |
|------|------|
| `make_search_data.py` | build a fixed, globally-shuffled per-θ subset (1M held-out test + large train pool) so every run uses identical, unbiased data — `THETA=5 python3 make_search_data.py` |
| `post_process.py` | scripted equivalent of the preprocessing notebooks (streams raw `.pt` straight from the zip, GPU tensor algebra) |
| `train_search.py` | the harness. One (config × θ × fraction × seed) per process, configured by env vars. Trains to **E=10** epochs, does a **fp32 full-1M test read at every epoch boundary** (clean per-epoch convergence curve), saves a model+optimizer checkpoint each epoch, and is **`RESUME=<ckpt>`-resumable** to extend past E=10. Writes `results_grid/{cfg}.json` with the final bounds and the per-epoch `ep_curve`. |
| `eval_pretrained.py` | evaluate a paper model on the unbiased test set — `THETA_IDX=5 python3 eval_pretrained.py` |
| `reproduce.py` | from-scratch reproduction of the paper's negativity signal (validation) |
| `plot_sweep.py` | negativity-vs-θ curve from the 11 pretrained models |
| `figs_for_paper/` | **deliverable**: a self-contained notebook + result JSONs that draw the two scaling figures (Negativity vs fraction, Sqc vs fraction) for θ/π = 0.20/0.25/0.30/0.40 — see its own README |

#### `train_search.py` — key knobs (env vars)

```
CFG_NAME   run/output name        DATADIR   data/theta{N}_search
FRAC       nested train fraction  SEED      init + per-epoch shuffle
N_LAYER N_EMBD N_HEAD FFN_MULT ACT          model architecture
OPT LR SCHED WARMUP WD GCLIP                 optimizer / schedule
MASK       none|hard|soft         AMP=1     bf16 autocast on the body
BUDGET     sample cap (backstop)  RESUME    checkpoint to continue from
```

The data-scaling grid (θ ∈ {4,5,6} peak region + θ8 deep-unlearnable control, frac
1 → 1/64) was run with a wide architecture
(`N_LAYER=12 N_EMBD=256 N_HEAD=8 FFN_MULT=4 ACT=silu OPT=adamw LR=3e-4 SCHED=const
WARMUP=500 WD=0.01 GCLIP=1.0 MASK=none AMP=1`).

> **Why two paradigms.** The paper paradigm is the record of what produced the
> published numbers and is kept untouched for reproducibility. The data-scaling
> paradigm decouples training length from data size (constant lr, fixed E and test
> set) so the data-efficiency of the bounds can be read cleanly — which the
> fixed-20-epoch notebook was not designed to measure.
