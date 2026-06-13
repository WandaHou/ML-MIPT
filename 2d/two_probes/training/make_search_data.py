"""Build a fixed, globally-shuffled theta5 subset for the training-paradigm search:
  - test  = 1M  (held-out, uniform across loops)
  - pool  = 40M (train pool, uniform across loops)
All search configs load these so comparisons use identical, unbiased data.
Saves RAW prepseq ({-1,0,1}); train_search.py does the +1 / trailing-0 / mask.

  python3 make_search_data.py
"""
import os, torch
ti = int(os.environ.get("THETA", "5"))     # which theta to build the shuffled search subset for
test_n, pool_n = 1_000_000, 78_000_000     # 78M = the paper's common train size across all theta
out = f"data/theta{ti}_search"; os.makedirs(out, exist_ok=True)
base = f"data/theta{ti}"
print("loading full all_* ...", flush=True)
prep = torch.load(f"{base}/all_prepseq_theta={ti}.pt", weights_only=True)
sh = torch.load(f"{base}/all_shadow_state_theta={ti}.pt", weights_only=True)
rho = torch.load(f"{base}/all_rhoS_theta={ti}.pt", weights_only=True)
N = prep.shape[0]
g = torch.Generator().manual_seed(0)
perm = torch.randperm(N, generator=g)[: test_n + pool_n]
ti_idx = perm[:test_n].sort().values            # sort for faster gather; order within split irrelevant
po_idx = perm[test_n:].sort().values
for name, idx in [("test", ti_idx), ("pool", po_idx)]:
    torch.save(prep[idx], f"{out}/{name}_prepseq.pt")
    torch.save(sh[idx], f"{out}/{name}_shadow.pt")
    torch.save(rho[idx], f"{out}/{name}_rhoS.pt")
    print(f"  saved {name}: {len(idx):,}", flush=True)
print(f"done -> {out}", flush=True)
