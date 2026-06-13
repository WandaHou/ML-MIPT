"""
Sample-complexity / scalability study for the 2D two-probe transformer agent.

Goal
----
For three representative theta regimes, train the agent on nested subsets of the
data (fractions 1, 1/2, 1/4, 1/8, 1/16 of the full train pool) *to convergence*,
and read out two variational bounds on the held-out test set:

  * Negativity  -> certified LOWER bound on the true measurement-induced
                   entanglement (learned entanglement witness, evaluated on the
                   experimental shadows).
  * Sqc         -> UPPER bound on the true post-measurement entropy (Klein's
                   inequality; shadows are unbiased for the true state).

As the training fraction shrinks the negativity lower bound collapses and the
Sqc upper bound rises; the *rate* at which the gap opens is the data-efficiency
signature of the learnability transition, and is expected to differ sharply
across the three theta regimes.

Design choices (locked in with the author)
------------------------------------------
* Train-to-convergence: each fraction is early-stopped on a FIXED held-out
  validation split, so the curve isolates sample complexity, not training length.
* Nested subsets against a FIXED test set and FIXED val set: differences in the
  negativity bound are pure witness-quality differences, not test-set noise.
* d = 5 only, 3 seeds per (theta, fraction)  ->  3 theta x 5 frac x 3 seed = 45 runs.
* Witness uses torch.linalg.eigh (rho^{T_2} is Hermitian) for an exactly
  orthonormal projector -- matters precisely where the certified negativity is
  small (the data-starved regime where the bound is about to vanish).

This file is import-safe (functions only) and runnable (edit Config + __main__).
It reuses TFM.py and utils.py from the parent training/ directory unchanged.
"""

from __future__ import annotations

import os
import sys
import json
from dataclasses import dataclass, field, asdict

import torch

# --- make the parent training/ modules importable (TFM.py, utils.py) ---------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from TFM import LlamaPredictor                      # noqa: E402
from utils import bSqc, Sa, shuffle                 # noqa: E402  (paper-faithful metrics)

dtype = torch.complex128


# =============================================================================
# Config
# =============================================================================
@dataclass
class Config:
    # --- experiment scope ---
    d: int = 5
    theta_idx: int = 5                               # set per-run; sweep externally
    fractions: tuple = (1.0, 0.5, 0.25, 0.125, 0.0625)
    seeds: tuple = (81, 82, 83)

    # --- data sizes (samples) ---
    full_train_size: int = 78_000_000               # size of the largest (fraction=1) train set
    val_size: int = 100_000                          # fixed validation split (early stopping only)
    test_size: int = 1_000_000                       # fixed test split (where bounds are read out)
    batch: int = 1_000

    # --- model (full 2D config from the paper) ---
    L_max: int = 36
    n_embd: int = 96
    n_layer: int = 36
    n_head: int = 48
    vocab_size: int = 3
    dropout_prob: float = 0.0

    # --- optimization / convergence ---
    # Convergence is governed by SAMPLES SEEN, not epochs (78M >> samples-to-plateau),
    # so the eval cadence is in absolute optimizer steps and is identical across fractions.
    lr: float = 1e-4
    max_epochs: int = 1000                           # large fallback; real cap is max_steps
    max_steps: int = 40_000                          # hard cap on optimizer steps (~40M samples @ batch 1k)
    eval_every_steps: int = 250                      # val cadence in absolute steps (same sample-rate for all fractions)
    val_eval_batches: int = 50                       # cap val batches per eval (decouple cost from val_size)
    patience: int = 12                               # early stop after this many non-improving evals
    min_delta: float = 1e-4                          # min val-loss improvement to count as progress

    # --- bound read-out ---
    use_eigh_neg: bool = True                        # rigorous orthonormal witness projector
    bounds_mask_on: bool = False                     # eval metrics with attention mask off (paper default)

    # --- split ---
    shuffle_seed: int = 0                            # GLOBAL shuffle before splitting (fixes the
                                                     # loop0-only test bias: makes test/val/train uniform across loops)

    # --- io ---
    data_dir: str = "../data"                        # expects {data_dir}/theta{idx}/all_*_theta={idx}.pt
    out_dir: str = "results"
    device: str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


# =============================================================================
# Rigorous negativity witness (eigh-based lower bound)
# =============================================================================
def neg_eigh(rhoS: torch.Tensor, rhoC: torch.Tensor) -> torch.Tensor:
    """Certified negativity LOWER bound: project experimental shadow rho_S onto the
    negative eigenspace of the *model's* partial transpose rho_C^{T_2}.

    For any projector P, -tr(P rho_S^{T_2}) <= N(rho_S); equality only for the
    optimal (true) projector. rho_C^{T_2} is Hermitian so eigh gives an exactly
    orthonormal projector.
    """
    rhoC_pt = rhoC.view(-1, 2, 2, 2, 2).permute(0, 1, 4, 3, 2).reshape(-1, 4, 4)
    rhoS_pt = rhoS.view(-1, 2, 2, 2, 2).permute(0, 1, 4, 3, 2).reshape(-1, 4, 4)
    rhoC_pt = 0.5 * (rhoC_pt + rhoC_pt.mH)           # symmetrize away numerical asymmetry
    e, v = torch.linalg.eigh(rhoC_pt)                # ascending real eigvals, orthonormal v
    mask = e < 0                                     # (B, 4)
    negative_v = v * mask.unsqueeze(1)               # zero non-negative eigvecs (columns)
    P = torch.bmm(negative_v, negative_v.mH)
    return -torch.vmap(torch.trace)(torch.bmm(P, rhoS_pt)).real


def neg_eig_legacy(rhoS: torch.Tensor, rhoC: torch.Tensor) -> torch.Tensor:
    """Original eig-based negativity (kept for exact paper reproduction / comparison)."""
    rhoC_pt = rhoC.view(-1, 2, 2, 2, 2).permute(0, 1, 4, 3, 2).reshape(-1, 4, 4)
    rhoS_pt = rhoS.view(-1, 2, 2, 2, 2).permute(0, 1, 4, 3, 2).reshape(-1, 4, 4)
    e, v = torch.linalg.eig(rhoC_pt)
    mask = e.real < 0
    negative_v = v * mask.unsqueeze(1)
    P = torch.bmm(negative_v, negative_v.mT.conj())
    return -torch.vmap(torch.trace)(torch.bmm(P, rhoS_pt)).real


# =============================================================================
# Data splitting:  fixed test | fixed val | nested train prefixes
# =============================================================================
def preprocess_prepseq(prepseq: torch.Tensor) -> torch.Tensor:
    """Paper preprocessing: map {-1,0,1}->{0,1,2} and append the trailing probe slot."""
    return torch.cat([prepseq + 1, torch.zeros(prepseq.shape[0], 1, dtype=prepseq.dtype)], -1)


def make_splits(prepseq_all, shadow_all, rhoS_all, cfg: Config):
    """Carve [test | val | train-pool] by index (non-overlapping, fixed across fractions).

    Returns batched test & val tensors and the (unbatched) train pool so each
    fraction can take a nested prefix of it.
    """
    M = prepseq_all.shape[0]
    need = cfg.test_size + cfg.val_size + cfg.full_train_size
    assert M >= need, f"Not enough data: have {M:,}, need test+val+train = {need:,}"

    prepseq_all = preprocess_prepseq(prepseq_all)
    S = prepseq_all.shape[-1]

    # GLOBAL shuffle before splitting so test/val/train are uniform across the 17
    # loops (the raw all_* is loop0,loop1,... in order; a contiguous split would put
    # the whole test set in loop0, which drifts ~2x from other loops). Fixed seed +
    # gather only the rows we need.
    g = torch.Generator().manual_seed(cfg.shuffle_seed)
    perm = torch.randperm(M, generator=g)[: cfg.test_size + cfg.val_size + cfg.full_train_size]
    prepseq_all = prepseq_all[perm]
    shadow_all = shadow_all[perm]
    rhoS_all = rhoS_all[perm]

    t, v = cfg.test_size, cfg.val_size
    sl_test = slice(0, t)
    sl_val = slice(t, t + v)
    sl_pool = slice(t + v, t + v + cfg.full_train_size)

    def batched(seq, sh, rho):
        return (seq.view(-1, cfg.batch, S),
                sh.view(-1, cfg.batch, 4),
                rho.view(-1, cfg.batch, 4, 4))

    test = batched(prepseq_all[sl_test], shadow_all[sl_test], rhoS_all[sl_test])
    val = batched(prepseq_all[sl_val], shadow_all[sl_val], rhoS_all[sl_val])
    pool = (prepseq_all[sl_pool], shadow_all[sl_pool], rhoS_all[sl_pool])   # unbatched
    return test, val, pool, S


def train_subset(pool, fraction: float, cfg: Config):
    """Nested prefix of the train pool -> batched train tensors for this fraction."""
    n = int(round(fraction * cfg.full_train_size))
    n = (n // cfg.batch) * cfg.batch                 # keep divisible by batch
    seq, sh, rho = (x[:n] for x in pool)
    S = seq.shape[-1]
    return (seq.view(-1, cfg.batch, S),
            sh.view(-1, cfg.batch, 4),
            rho.view(-1, cfg.batch, 4, 4))


# =============================================================================
# Loss & bound evaluation
# =============================================================================
def nll_loss(rhoC, shadow):
    probs = torch.bmm(torch.bmm(shadow.conj().unsqueeze(1), rhoC),
                      shadow.unsqueeze(-1)).view(-1).real
    return -probs.clamp_min(1e-12).log().mean()


@torch.no_grad()
def eval_val_loss(model, val, cfg: Config) -> float:
    """Cheap early-stopping signal: NLL on a small fixed val subset, mask ON
    (same objective as training). Capped at val_eval_batches to stay light."""
    model.eval()
    seq, sh, _ = val
    nb = min(seq.shape[0], cfg.val_eval_batches)
    tot = 0.0
    for i in range(nb):
        rhoC = model(seq[i].to(cfg.device), True)               # mask ON = training objective
        tot += nll_loss(rhoC, sh[i].to(cfg.device)).item()
    model.train()
    return tot / nb


@torch.no_grad()
def eval_bounds(model, test, cfg: Config) -> dict:
    """Per-sample test-set read-out of the two bounds (+ entropy pieces + loss)."""
    model.eval()
    seq, sh, rho = test
    neg_fn = neg_eigh if cfg.use_eigh_neg else neg_eig_legacy
    out = {"Neg": [], "Sqc": [], "Sa": [], "loss": []}
    for i in range(seq.shape[0]):
        p, s, r = seq[i].to(cfg.device), sh[i].to(cfg.device), rho[i].to(cfg.device)
        rhoC = model(p, cfg.bounds_mask_on)
        out["Neg"].append(neg_fn(r, rhoC).cpu())
        out["Sqc"].append(bSqc(r, rhoC).cpu())
        out["Sa"].append(Sa(r, rhoC).cpu())
        out["loss"].append(nll_loss(rhoC, s).cpu().reshape(1))
    model.train()
    return {k: torch.cat(v) for k, v in out.items()}


# =============================================================================
# Train one (fraction, seed) to convergence
# =============================================================================
def train_one(pool, val, test, fraction: float, seed: int, cfg: Config) -> dict:
    torch.manual_seed(seed)
    if cfg.device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = LlamaPredictor(L_max=cfg.L_max, d=cfg.d, n_embd=cfg.n_embd,
                           n_layer=cfg.n_layer, n_head=cfg.n_head,
                           vocab_size=cfg.vocab_size,
                           dropout_prob=cfg.dropout_prob).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    train = train_subset(pool, fraction, cfg)
    n_batches = train[0].shape[0]
    eval_every = cfg.eval_every_steps

    best_val, best_state, since_improve = float("inf"), None, 0
    history = {"val_loss": [], "train_loss": [], "step": []}
    step = 0
    stop = False

    for epoch in range(cfg.max_epochs):
        # shuffle individual samples each epoch (paper-faithful)
        flat = [x.reshape(-1, *x.shape[2:]) for x in train]
        flat = shuffle(*flat)
        train = tuple(f.view(orig.shape) for f, orig in zip(flat, train))
        seq, sh, _ = train

        model.train()
        for i in range(n_batches):
            rhoC = model(seq[i].to(cfg.device), True)               # mask ON for training
            loss = nll_loss(rhoC, sh[i].to(cfg.device))
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1

            if step % eval_every == 0:
                vl = eval_val_loss(model, val, cfg)
                history["val_loss"].append(vl)
                history["train_loss"].append(loss.item())
                history["step"].append(step)
                if vl < best_val - cfg.min_delta:
                    best_val, since_improve = vl, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    since_improve += 1
                print(f"  [frac={fraction:.4f} seed={seed}] epoch {epoch} step {step} "
                      f"train {loss.item():.4f} | val {vl:.4f} | best {best_val:.4f} "
                      f"| wait {since_improve}/{cfg.patience}", flush=True)
                if since_improve >= cfg.patience:
                    stop = True; break
            if step >= cfg.max_steps:
                stop = True; break
        if stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    bounds = eval_bounds(model, test, cfg)
    return {"bounds": bounds, "history": history, "best_val": best_val,
            "n_train": int(n_batches * cfg.batch), "stopped_step": step}


# =============================================================================
# Main sweep (one theta_idx; sweep theta externally or in __main__)
# =============================================================================
def run(cfg: Config):
    os.makedirs(os.path.join(cfg.out_dir, "bounds"), exist_ok=True)
    os.makedirs(os.path.join(cfg.out_dir, "history"), exist_ok=True)

    ti = cfg.theta_idx
    base = os.path.join(cfg.data_dir, f"theta{ti}")
    prepseq_all = torch.load(f"{base}/all_prepseq_theta={ti}.pt", weights_only=True)
    shadow_all = torch.load(f"{base}/all_shadow_state_theta={ti}.pt", weights_only=True)
    rhoS_all = torch.load(f"{base}/all_rhoS_theta={ti}.pt", weights_only=True)

    test, val, pool, S = make_splits(prepseq_all, shadow_all, rhoS_all, cfg)
    print(f"theta_idx={ti}: seq_len={S} | test={cfg.test_size:,} val={cfg.val_size:,} "
          f"pool={cfg.full_train_size:,} | device={cfg.device}")

    for fraction in cfg.fractions:
        for seed in cfg.seeds:
            tag = f"d={cfg.d}_theta={ti}_frac={fraction:.4f}_seed={seed}"
            print(f"==== {tag} ====")
            res = train_one(pool, val, test, fraction, seed, cfg)
            torch.save({"bounds": res["bounds"], "n_train": res["n_train"],
                        "fraction": fraction, "seed": seed, "theta_idx": ti,
                        "d": cfg.d, "best_val": res["best_val"],
                        "config": asdict(cfg)},
                       os.path.join(cfg.out_dir, "bounds", tag + ".pt"))
            torch.save(res["history"],
                       os.path.join(cfg.out_dir, "history", tag + ".pt"))
            m = {k: float(v.mean()) for k, v in res["bounds"].items()}
            print(f"  -> mean Neg(lb)={m['Neg']:+.4f}  Sqc(ub)={m['Sqc']:.4f}  "
                  f"Sa={m['Sa']:.4f}  test_loss={m['loss']:.4f}")


if __name__ == "__main__":
    cfg = Config()
    # Sweep the three representative theta indices here once chosen, e.g.:
    #   for ti in (0, 5, 10):
    #       cfg.theta_idx = ti; run(cfg)
    run(cfg)
