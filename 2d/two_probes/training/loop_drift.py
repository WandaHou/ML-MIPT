"""
Visualize loop-to-loop drift: evaluate the pretrained theta model on a chunk from
each of the 17 loop-regions of all_* (concatenated in loop order), giving
negativity / Sqc vs loop index. Also report the proper GLOBALLY-SHUFFLED test
value (uniform random 1M) — the unbiased estimate a shuffled split would give.

  THETA_IDX=5 CUDA_VISIBLE_DEVICES=0 python3 loop_drift.py
"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TFM import LlamaPredictor
from utils import bSqc, Neg, Sa

theta_idx = int(os.environ.get("THETA_IDX", "5"))
batch = 1000
chunk = 400_000          # samples evaluated per loop
n_loops = 17
device = torch.device("cuda")

mdl = LlamaPredictor(36, 5, 96, 36, 48, 3, 0.0).to(device)
ck = torch.load(f"save/models/model_d5_theta_idx{theta_idx}_epoch0019_step0019.pt",
                map_location=device, weights_only=False)
mdl.load_state_dict(ck["model_state_dict"]); mdl.eval()

base = f"data/theta{theta_idx}"
print("loading full all_* ...", flush=True)
prepseq = torch.load(f"{base}/all_prepseq_theta={theta_idx}.pt", weights_only=True)
shadow = torch.load(f"{base}/all_shadow_state_theta={theta_idx}.pt", weights_only=True)
rhoS = torch.load(f"{base}/all_rhoS_theta={theta_idx}.pt", weights_only=True)
prepseq = torch.cat([prepseq + 1, torch.zeros(prepseq.shape[0], 1, dtype=prepseq.dtype)], -1)
N = prepseq.shape[0]
loop_len = N // n_loops
print(f"  N={N:,}  loop_len~{loop_len:,}", flush=True)


@torch.no_grad()
def eval_idx(idx):
    idx = idx[: (len(idx) // batch) * batch]
    negs, sqcs = [], []
    for k in range(0, len(idx), batch):
        b = idx[k:k + batch]
        rhoC = mdl(prepseq[b].to(device), False)
        negs.append(Neg(rhoS[b].to(device), rhoC).cpu())
        sqcs.append(bSqc(rhoS[b].to(device), rhoC).cpu())
    neg = torch.cat(negs); sqc = torch.cat(sqcs)
    return neg.mean().item(), (neg.std() / neg.numel() ** 0.5).item(), sqc.mean().item()


print(f"\n=== theta_idx={theta_idx}: negativity vs loop (chunk={chunk:,}) ===", flush=True)
t0 = time.time()
rows = []
for L in range(n_loops):
    s = L * loop_len
    nm, ne, qm = eval_idx(torch.arange(s, s + chunk))
    rows.append((L, nm, ne, qm))
    print(f"  loop {L:2d}: Neg={nm:+.4f}±{ne:.4f}  Sqc={qm:.4f}", flush=True)

g = torch.Generator().manual_seed(0)
ridx = torch.randperm(N, generator=g)[:1_000_000].sort().values
rn, re, rq = eval_idx(ridx)
print(f"\n  GLOBAL-SHUFFLE test (uniform random 1M): Neg={rn:+.4f}±{re:.4f}  Sqc={rq:.4f}", flush=True)
print(f"  vs loop0-only (paper) first chunk: Neg={rows[0][1]:+.4f}", flush=True)
torch.save({"rows": rows, "shuffle": (rn, re, rq), "theta_idx": theta_idx},
           f"results_pretrained/loop_drift_theta={theta_idx}.pt")
print(f"  wall {time.time()-t0:.0f}s -> results_pretrained/loop_drift_theta={theta_idx}.pt", flush=True)
