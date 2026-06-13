"""One training-loop worker for the concurrency sweep. Tiny model is latency-bound
at batch 1000 (~16GB), so several workers can share one H200 and stack throughput.
Launch N copies on the same GPU and sum their samples/s.

  CUDA_VISIBLE_DEVICES=1 python3 bench_concurrent.py <tag> <window_s>
"""
import time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from TFM import LlamaPredictor

tag = sys.argv[1] if len(sys.argv) > 1 else "0"
WIN = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
dev = "cuda"; B = 1000; N = 500_000

prep = torch.load("../data/theta0/all_prepseq_theta=0.pt", weights_only=True)[:N]
prep = torch.cat([prep + 1, torch.zeros(prep.shape[0], 1, dtype=prep.dtype)], -1).view(-1, B, 35)
sh = torch.load("../data/theta0/all_shadow_state_theta=0.pt", weights_only=True)[:N].view(-1, B, 4)
nb = prep.shape[0]
mdl = LlamaPredictor(36, 5, 96, 36, 48, 3, 0.0).to(dev)
opt = torch.optim.Adam(mdl.parameters(), 1e-4)


def step(i):
    rho = mdl(prep[i % nb].to(dev), True)
    s = sh[i % nb].to(dev)
    p = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rho), s.unsqueeze(-1)).view(-1).real
    loss = -p.clamp_min(1e-12).log().mean()
    opt.zero_grad(); loss.backward(); opt.step()


for i in range(10):
    step(i)
torch.cuda.synchronize()
t = time.time(); n = 0
while time.time() - t < WIN:
    step(n); n += 1
torch.cuda.synchronize()
dt = time.time() - t
print(f"proc {tag}: {n*B/dt:,.0f} samples/s  ({n} steps / {dt:.1f}s) "
      f"mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
