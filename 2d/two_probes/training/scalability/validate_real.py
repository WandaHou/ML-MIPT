"""
Quick end-to-end validation of run_scalability on REAL theta0 data.

Uses the real model config (96/36/48) but a small data budget + few epochs, just
to confirm: real data loads, the real model trains through the masked path on
transformers 5.2.0, and the eigh bounds come out physically sensible on real
shadows (negativity should be clearly positive for genuinely entangled data).
Also reports wall time / throughput to help size the full 45-run sweep.
"""
import time
import torch
import run_scalability as R

cfg = R.Config(
    d=5, theta_idx=0,
    fractions=(1.0,), seeds=(81,),
    full_train_size=1_000_000, val_size=200_000, test_size=200_000, batch=1000,
    n_embd=96, n_layer=36, n_head=48,            # REAL model
    lr=1e-4, max_epochs=1000, max_steps=6000, eval_every_steps=200,
    val_eval_batches=50, patience=8,
    data_dir="../data", out_dir="results_validate",
    device="cuda" if torch.cuda.is_available() else "cpu",
)
print(f"device={cfg.device}  model={cfg.n_embd}/{cfg.n_layer}/{cfg.n_head}")
t0 = time.time()
R.run(cfg)
print(f"\nwall time: {time.time()-t0:.1f}s")
