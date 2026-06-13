"""
Load a PRE-TRAINED saved model (save/models/model_d5_theta_idx{t}_epoch0019_step0019.pt,
= 20-epoch trained) and evaluate the physical observables on the held-out test set —
no training needed. Confirms the negativity / QC-entropy signal matches expectations:
  theta_idx=5 (pi/4, near-critical) -> clearly POSITIVE negativity
  theta_idx=0 (disentangled)        -> negativity ~ 0

  THETA_IDX=5 CUDA_VISIBLE_DEVICES=1 python3 eval_pretrained.py
"""
import os, sys, time
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from TFM import LlamaPredictor
from utils import bSqc, Neg, Sa                      # original eig-based metrics

theta_idx = int(os.environ.get("THETA_IDX", "5"))
d = 5
test_size = 1_000_000
batch = 1000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt_path = f"save/models/model_d5_theta_idx{theta_idx}_epoch0019_step0019.pt"

print(f"theta_idx={theta_idx}  d={d}  device={device}", flush=True)

# ---- model ----
mdl = LlamaPredictor(36, d, 96, 36, 48, 3, 0.0).to(device)
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
miss = mdl.load_state_dict(sd, strict=False)
print(f"loaded {ckpt_path}", flush=True)
print(f"  missing keys: {len(miss.missing_keys)}  unexpected: {len(miss.unexpected_keys)}", flush=True)
if miss.missing_keys[:5]:
    print(f"  e.g. missing: {miss.missing_keys[:5]}", flush=True)
if miss.unexpected_keys[:5]:
    print(f"  e.g. unexpected: {miss.unexpected_keys[:5]}", flush=True)
mdl.eval()

# ---- test data = first 1M (the held-out split used in training) ----
base = f"data/theta{theta_idx}"
prepseq = torch.load(f"{base}/all_prepseq_theta={theta_idx}.pt", weights_only=True)[:test_size]
shadow = torch.load(f"{base}/all_shadow_state_theta={theta_idx}.pt", weights_only=True)[:test_size]
rhoS = torch.load(f"{base}/all_rhoS_theta={theta_idx}.pt", weights_only=True)[:test_size]
prepseq = torch.cat([prepseq + 1, torch.zeros(prepseq.shape[0], 1, dtype=prepseq.dtype)], -1)
S = prepseq.shape[-1]
prepseq = prepseq.view(-1, batch, S); shadow = shadow.view(-1, batch, 4); rhoS = rhoS.view(-1, batch, 4, 4)
nb = prepseq.shape[0]
print(f"  test set: {test_size:,} samples in {nb} batches, seq_len {S}", flush=True)

# ---- evaluate (mask OFF, like the paper's test eval) ----
Negs, Sqcs, Sas, losses = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for j in range(nb):
        p = prepseq[j].to(device); s = shadow[j].to(device); r = rhoS[j].to(device)
        rhoC = mdl(p, False)
        Negs.append(Neg(r, rhoC).cpu())
        Sqcs.append(bSqc(r, rhoC).cpu())
        Sas.append(Sa(r, rhoC).cpu())
        pr = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rhoC), s.unsqueeze(-1)).view(-1).real
        losses.append((-pr.clamp_min(1e-12).log()).cpu())
        if (j + 1) % 200 == 0:
            print(f"  ...{j+1}/{nb} batches", flush=True)

neg = torch.cat(Negs); sqc = torch.cat(Sqcs); sa = torch.cat(Sas); ls = torch.cat(losses)
sem = lambda x: (x.std() / x.numel() ** 0.5).item()
os.makedirs("results_pretrained", exist_ok=True)
torch.save({"Neg": neg, "Sqc": sqc, "Sa": sa, "loss": ls, "theta_idx": theta_idx},
           f"results_pretrained/pretrained_theta={theta_idx}.pt")

print(f"\n=== PRE-TRAINED model (20 epoch) on theta_idx={theta_idx} test set ===", flush=True)
print(f"  Negativity (lower bound) = {neg.mean():+.4f} ± {sem(neg):.4f}", flush=True)
print(f"  Sqc / QC-entropy (upper) = {sqc.mean():.4f} ± {sem(sqc):.4f}", flush=True)
print(f"  Sa                       = {sa.mean():.4f}", flush=True)
print(f"  Coherent info I = Sa-Sqc = {(sa-sqc).mean():+.4f}", flush=True)
print(f"  test loss (NLL)          = {ls.mean():.4f}", flush=True)
print(f"  eval wall {time.time()-t0:.0f}s -> results_pretrained/pretrained_theta={theta_idx}.pt", flush=True)
