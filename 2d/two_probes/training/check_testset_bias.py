"""
Does using 'first 1M' (= loop0 only) as the test set bias the observables?
Evaluate the SAME pretrained theta5 model on several 1M subsets of the full data
and compare Neg / Sqc. If they agree, loop0 is representative; if not, the
loop0-only test set is non-uniform and we should shuffle globally before splitting.

Confound note: 'first-1M' is the held-out test split (NOT trained on); the other
subsets were mostly in training, so a small Sqc gap is the (expected) train/test
generalization gap. The clean cross-loop comparison is last-1M vs middle-1M vs
random-1M (all 'mostly trained') -- if THOSE differ, it's genuine loop drift.

  THETA_IDX=5 CUDA_VISIBLE_DEVICES=1 python3 check_testset_bias.py
"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TFM import LlamaPredictor
from utils import bSqc, Neg, Sa

theta_idx = int(os.environ.get("THETA_IDX", "5"))
batch = 1000
M = 1_000_000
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
print(f"  N = {N:,}  (loop0 ~ first {N//17/1e6:.1f}M)", flush=True)


@torch.no_grad()
def eval_idx(idx, label):
    idx = idx[: (len(idx) // batch) * batch]
    negs, sqcs, sas = [], [], []
    for k in range(0, len(idx), batch):
        b = idx[k:k + batch]
        p = prepseq[b].to(device); r = rhoS[b].to(device)
        rhoC = mdl(p, False)
        negs.append(Neg(r, rhoC).cpu()); sqcs.append(bSqc(r, rhoC).cpu()); sas.append(Sa(r, rhoC).cpu())
    neg = torch.cat(negs); sqc = torch.cat(sqcs); sa = torch.cat(sas)
    print(f"  {label:38s} Neg={neg.mean():+.4f}±{neg.std()/neg.numel()**0.5:.4f}  "
          f"Sqc={sqc.mean():.4f}  Sa={sa.mean():.4f}  I={(sa-sqc).mean():+.4f}", flush=True)
    return neg.mean().item(), sqc.mean().item()


g = torch.Generator().manual_seed(0)
randperm = torch.randperm(N, generator=g)[:M].sort().values
print(f"\n=== theta_idx={theta_idx}: same pretrained model on different 1M test subsets ===", flush=True)
t0 = time.time()
eval_idx(torch.arange(0, M), "first-1M  (loop0, HELD-OUT test)")
eval_idx(torch.arange(N // 2, N // 2 + M), "middle-1M (trained)")
eval_idx(torch.arange(N - M, N), "last-1M   (~loop16, trained)")
eval_idx(randperm, "uniform-random-1M (all loops, trained)")
print(f"  wall {time.time()-t0:.0f}s", flush=True)
