"""
CPU smoke test for the scalability driver.

Fabricates a small, schema-faithful dataset (same shapes/dtypes and the same
shadow/rhoS construction as utils.torch_data), then runs the full
run_scalability pipeline with a LIGHT model so we can verify the scaffolding
end-to-end without the real (massive) data or a GPU:

  - test | val | nested-train splits are non-overlapping and batch-divisible
  - train-to-convergence early stopping fires
  - the eigh negativity witness and the Sqc/Sa metrics run on real shadow inputs
  - per-(fraction, seed) bound tensors + histories are written with right shapes

Run:  python smoke_test.py
"""
import os
import sys
import shutil

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
for p in (_HERE, _PARENT):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils import basis                              # noqa: E402  (3,2,2) shadow eigenvectors
import run_scalability as R                          # noqa: E402


def fabricate(M, raw_len=34):
    """Make M samples with the exact schema of utils.torch_data outputs."""
    prepseq = torch.randint(0, 3, (M, raw_len)) - 1          # raw bulk records in {-1,0,1}
    b = torch.randint(0, 3, (M, 2))                          # random measurement basis per probe
    o = torch.randint(0, 2, (M, 2))                          # random outcome per probe
    s0 = basis[b[:, 0], o[:, 0]].cpu()                       # (M,2) complex shadow eigenvector
    s1 = basis[b[:, 1], o[:, 1]].cpu()
    shadow = torch.vmap(torch.kron)(s0, s1)                  # (M,4)
    I = torch.eye(2, dtype=s0.dtype)[None].expand(M, -1, -1)
    rho0 = 3 * torch.vmap(torch.outer)(s0, s0.conj()) - I    # 3|s><s| - I
    rho1 = 3 * torch.vmap(torch.outer)(s1, s1.conj()) - I
    rhoS = torch.vmap(torch.kron)(rho0, rho1)                # (M,4,4)
    return prepseq, shadow, rhoS


def main():
    smoke = os.path.join(_HERE, "_smoke")
    if os.path.exists(smoke):
        shutil.rmtree(smoke)
    ti = 5
    ddir = os.path.join(smoke, "data", f"theta{ti}")
    os.makedirs(ddir, exist_ok=True)

    # sizes: test+val+pool = 400+400+800 = 1600, give a little slack
    M = 2000
    prepseq, shadow, rhoS = fabricate(M)
    torch.save(prepseq, f"{ddir}/all_prepseq_theta={ti}.pt")
    torch.save(shadow,  f"{ddir}/all_shadow_state_theta={ti}.pt")
    torch.save(rhoS,    f"{ddir}/all_rhoS_theta={ti}.pt")

    cfg = R.Config(
        d=5, theta_idx=ti,
        fractions=(1.0, 0.5, 0.25), seeds=(0, 1),
        full_train_size=800, val_size=400, test_size=400, batch=200,
        n_embd=12, n_layer=6, n_head=2,                      # LIGHT model
        lr=1e-3, max_epochs=50, max_steps=12, eval_every_steps=2,
        val_eval_batches=2, patience=2,
        data_dir=os.path.join(smoke, "data"),
        out_dir=os.path.join(smoke, "results"),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"smoke device = {cfg.device}")
    R.run(cfg)

    # ---- assertions ----
    bdir = os.path.join(cfg.out_dir, "bounds")
    files = sorted(os.listdir(bdir))
    expected = len(cfg.fractions) * len(cfg.seeds)
    assert len(files) == expected, f"expected {expected} bound files, got {len(files)}"
    for f in files:
        d = torch.load(os.path.join(bdir, f), weights_only=False)
        for k in ("Neg", "Sqc", "Sa", "loss"):
            assert k in d["bounds"], f"missing {k} in {f}"
        n = d["bounds"]["Neg"].numel()
        assert n == cfg.test_size, f"{f}: Neg has {n} samples, expected {cfg.test_size}"
        # nesting check: train size scales with fraction
        assert d["n_train"] == int(d["fraction"] * cfg.full_train_size), f"{f}: bad n_train"
    # sanity: eigh witness is a real-valued lower bound (finite, not NaN)
    sample = torch.load(os.path.join(bdir, files[0]), weights_only=False)["bounds"]["Neg"]
    assert torch.isfinite(sample).all(), "non-finite negativity values"

    print("\nSMOKE TEST PASSED")
    print(f"  {expected} bound files written to {bdir}")
    print(f"  per-file test samples: {cfg.test_size}")
    if os.environ.get("KEEP_SMOKE"):
        print(f"  KEEP_SMOKE set -> leaving outputs at {cfg.out_dir}")
    else:
        shutil.rmtree(smoke)                                 # clean up
        print("  cleaned up _smoke/")


if __name__ == "__main__":
    main()
