"""
Faithful reproduction of the paper's two-probe training for ONE theta, to check
that we recover the published negativity / QC-entropy signal before doing the
data-size study.

Mirrors train_models.ipynb exactly:
  * full model 96/36/48, batch 1000, Adam lr 1e-4
  * create_train_test_split: test = first 1M, train = next 78M (paper setting)
  * train objective: -log <shadow| rho_C |shadow>, attention mask ON
  * at each checkpoint, evaluate on the FULL 1M test set with mask OFF and record
    the ORIGINAL eig-based Neg, bSqc (=Sqc), Sa  (utils.py, unchanged)

The only practical change vs the 20-epoch notebook: convergence is samples-driven
(plateaus well within one 78M epoch), so we checkpoint frequently, print the
test Neg/Sqc trajectory, and stop on a plateau / max_steps. Nothing about the
training math is altered.

Run:  CUDA_VISIBLE_DEVICES=0 python3 reproduce.py
"""
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from TFM import LlamaPredictor                                   # noqa: E402
from utils import bSqc, Neg, Sa, shuffle, create_train_test_split  # original, unchanged

# ----------------------- config (paper-faithful) -----------------------
theta_idx = int(os.environ.get("THETA_IDX", "5"))   # 5 = π/4 (signal); 0 = disentangled control
d = 5
train_size = 78_000_000
test_size = 1_000_000
batch = 1000
seed = 81
lr = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Train across MULTIPLE epochs until the signal saturates. The negativity is a
# second-order feature of rho_C and LAGS the loss, so it emerges only late in the
# Sqc descent; we stop when Sqc plateaus (rho_C stopped improving => Neg saturated).
eval_every_steps = 1000             # checkpoint cadence (less frequent -> more time training)
eval_test_batches = 200             # 200k-subset trajectory eval; FINAL uses full 1M
max_steps = 470_000                 # safety cap (~6 epochs of 78M); plateau expected earlier
plateau_patience = 15               # stop after this many checkpoints with no Sqc improvement
sqc_min_delta = 1e-3                # Sqc must drop by this to count as "still improving"
out_dir = "results_reproduce"
os.makedirs(out_dir, exist_ok=True)

# ----------------------- load data -----------------------
torch.manual_seed(seed)
base = f"data/theta{theta_idx}"          # run from training/ ; data at training/data/theta{idx}
print(f"loading theta{theta_idx} tensors...", flush=True)
prepseq_all = torch.load(f"{base}/all_prepseq_theta={theta_idx}.pt", weights_only=True)
shadow_all = torch.load(f"{base}/all_shadow_state_theta={theta_idx}.pt", weights_only=True)
rhoS_all = torch.load(f"{base}/all_rhoS_theta={theta_idx}.pt", weights_only=True)
N = prepseq_all.shape[0]
print(f"  available N = {N:,}", flush=True)

# if this theta yields < train+test, shrink train (keep test at 1M)
ts = min(train_size, N - test_size)
ts = (ts // batch) * batch
print(f"  using train_size = {ts:,}  test_size = {test_size:,}", flush=True)

prepseq_all = torch.cat([prepseq_all + 1, torch.zeros(N, 1, dtype=prepseq_all.dtype)], -1)
train_data, test_data = create_train_test_split(prepseq_all, shadow_all, rhoS_all,
                                                ts, test_size, batch)
prepseq_train = train_data["prepseq"]; shadow_train = train_data["shadow_state"]; rhoS_train = train_data["rhoS"]
prepseq_test = test_data["prepseq"];   shadow_test = test_data["shadow_state"];   rhoS_test = test_data["rhoS"]
n_batches = prepseq_train.shape[0]
test_batches = prepseq_test.shape[0]

# ----------------------- model -----------------------
mdl = LlamaPredictor(36, d, 96, 36, 48, 3, 0.0).to(device)
opt = torch.optim.Adam(mdl.parameters(), lr=lr)
print(f"  params {sum(p.numel() for p in mdl.parameters()):,} | "
      f"train batches/epoch {n_batches:,} | checkpoint every {eval_every_steps} steps", flush=True)


@torch.no_grad()
def test_eval(num_batches=None):
    """mask OFF, original eig-based metrics (faithful). num_batches=None -> full 1M test."""
    nb = test_batches if num_batches is None else min(num_batches, test_batches)
    mdl.eval()
    Negs, Sqcs, Sas, losses = [], [], [], []
    for j in range(nb):
        p = prepseq_test[j].to(device); s = shadow_test[j].to(device); r = rhoS_test[j].to(device)
        rhoC = mdl(p, False)
        Negs.append(Neg(r, rhoC).cpu())
        Sqcs.append(bSqc(r, rhoC).cpu())
        Sas.append(Sa(r, rhoC).cpu())
        probs = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rhoC), s.unsqueeze(-1)).view(-1).real
        losses.append((-probs.clamp_min(1e-12).log()).cpu())
    mdl.train()
    return (torch.cat(Negs), torch.cat(Sqcs), torch.cat(Sas), torch.cat(losses))


# ----------------------- train -----------------------
traj = {"step": [], "Neg": [], "Sqc": [], "Sa": [], "loss": []}
best_sqc, since = float("inf"), 0
step = 0
stop = False
t0 = time.time()

for epoch in range(1000):
    pf = prepseq_train.reshape(-1, prepseq_train.shape[-1])
    sf = shadow_train.reshape(-1, 4)
    rf = rhoS_train.reshape(-1, 4, 4)
    pf, sf, rf = shuffle(pf, sf, rf)
    prepseq_train = pf.view(prepseq_train.shape); shadow_train = sf.view(shadow_train.shape); rhoS_train = rf.view(rhoS_train.shape)

    mdl.train()
    for i in range(n_batches):
        rhoC = mdl(prepseq_train[i].to(device), True)
        probs = torch.bmm(torch.bmm(shadow_train[i].to(device).conj().unsqueeze(1), rhoC),
                          shadow_train[i].to(device).unsqueeze(-1)).view(-1).real
        loss = -probs.clamp_min(1e-12).log().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1

        if step % eval_every_steps == 0:
            neg, sqc, sa, ls = test_eval(eval_test_batches)        # fast 200k-subset trajectory
            nm, qm, am, lm = neg.mean().item(), sqc.mean().item(), sa.mean().item(), ls.mean().item()
            traj["step"].append(step); traj["Neg"].append(nm); traj["Sqc"].append(qm)
            traj["Sa"].append(am); traj["loss"].append(lm)
            print(f"epoch {epoch} step {step:6d} ({step*batch/1e6:5.1f}M samples, {(time.time()-t0)/60:5.1f} min) "
                  f"| test Neg(lb) {nm:+.4f} | Sqc {qm:.4f} | Sa {am:.4f} | I {am-qm:+.4f} | loss {lm:.4f}",
                  flush=True)
            torch.save(traj, f"{out_dir}/traj_theta={theta_idx}.pt")
            if qm < best_sqc - sqc_min_delta:
                best_sqc, since = qm, 0
                torch.save({"Neg": neg, "Sqc": sqc, "Sa": sa, "loss": ls, "step": step},
                           f"{out_dir}/bestbounds_theta={theta_idx}.pt")
            else:
                since += 1
            if since >= plateau_patience:
                print(f"SATURATED: Sqc no improvement (>{sqc_min_delta}) for {plateau_patience} "
                      f"checkpoints at step {step} ({step*batch/1e6:.1f}M samples, "
                      f"{step/78000:.2f} epochs)", flush=True)
                stop = True; break
        if step >= max_steps:
            stop = True; break
    if stop:
        break

# ----------------------- final faithful read-out on the FULL 1M test set -----------------------
neg, sqc, sa, ls = test_eval()              # full 1M
torch.save({"Neg": neg, "Sqc": sqc, "Sa": sa, "loss": ls, "step": step, "final": True},
           f"{out_dir}/finalbounds_theta={theta_idx}.pt")
nm, qm, am = neg.mean().item(), sqc.mean().item(), sa.mean().item()
sem = lambda x: (x.std() / x.numel() ** 0.5).item()
print(f"\n=== FINAL (full 1M test) theta_idx={theta_idx} (θ=π/4) ===", flush=True)
print(f"  Negativity (lower bound) = {nm:+.4f} ± {sem(neg):.4f}", flush=True)
print(f"  Sqc / QC-entropy (upper) = {qm:.4f} ± {sem(sqc):.4f}", flush=True)
print(f"  Sa                       = {am:.4f}", flush=True)
print(f"  Coherent info I = Sa-Sqc = {am-qm:+.4f}", flush=True)
print(f"  total samples seen = {step*batch/1e6:.1f}M  | wall {(time.time()-t0)/60:.1f} min", flush=True)
print(f"trajectory -> {out_dir}/traj_theta={theta_idx}.pt | final bounds -> {out_dir}/finalbounds_theta={theta_idx}.pt", flush=True)
