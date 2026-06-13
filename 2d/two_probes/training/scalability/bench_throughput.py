"""Pure training-throughput micro-benchmark for the real 96/36/48 model on H200.
No val, no bounds — just measures forward+backward+step rate to size the full sweep.
Run on a dedicated GPU, e.g.  CUDA_VISIBLE_DEVICES=1 python3 bench_throughput.py
"""
import time
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from TFM import LlamaPredictor

dev = "cuda"
B = 1000
N = 2_000_000

print("loading prepseq+shadow (first 2M)...", flush=True)
prep = torch.load("../data/theta0/all_prepseq_theta=0.pt", weights_only=True)[:N]
prep = torch.cat([prep + 1, torch.zeros(prep.shape[0], 1, dtype=prep.dtype)], -1)
sh = torch.load("../data/theta0/all_shadow_state_theta=0.pt", weights_only=True)[:N]
prep = prep.view(-1, B, prep.shape[-1])
sh = sh.view(-1, B, 4)
print(f"  prep {tuple(prep.shape)}  sh {tuple(sh.shape)}", flush=True)

mdl = LlamaPredictor(36, 5, 96, 36, 48, 3, 0.0).to(dev)
opt = torch.optim.Adam(mdl.parameters(), 1e-4)
nparam = sum(p.numel() for p in mdl.parameters())
print(f"  model params: {nparam:,}", flush=True)


def step(i, mask):
    rhoC = mdl(prep[i].to(dev), mask)
    s = sh[i].to(dev)
    p = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rhoC), s.unsqueeze(-1)).view(-1).real
    loss = -p.clamp_min(1e-12).log().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


for mask in (True, False):
    for i in range(8):           # warmup
        step(i, mask)
    torch.cuda.synchronize()
    t = time.time()
    NST = 150
    for i in range(8, 8 + NST):
        step(i % prep.shape[0], mask)
    torch.cuda.synchronize()
    dt = time.time() - t
    print(f"mask={mask}:  {NST} steps in {dt:.1f}s  ->  {NST/dt:.2f} steps/s, "
          f"{NST*B/dt:,.0f} samples/s  | 78M-sample epoch ~ {78e6/(NST*B/dt)/60:.1f} min",
          flush=True)
