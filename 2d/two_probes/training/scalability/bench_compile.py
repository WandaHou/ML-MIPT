"""Does torch.compile speed up the deep-narrow (36-layer, hidden 96) model?
batch/bf16/complex64 didn't help (launch-overhead bound) -> compile may fuse kernels.
Run:  CUDA_VISIBLE_DEVICES=1 python3 bench_compile.py
"""
import time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from TFM import LlamaPredictor

dev = "cuda"; B = 1000; N = 1_000_000
prep = torch.load("../data/theta0/all_prepseq_theta=0.pt", weights_only=True)[:N]
prep = torch.cat([prep + 1, torch.zeros(prep.shape[0], 1, dtype=prep.dtype)], -1).view(-1, B, 35)
sh = torch.load("../data/theta0/all_shadow_state_theta=0.pt", weights_only=True)[:N].view(-1, B, 4)


def make():
    m = LlamaPredictor(36, 5, 96, 36, 48, 3, 0.0).to(dev)
    return m, torch.optim.Adam(m.parameters(), 1e-4)


def bench(tag, mdl, opt, mask=True, warmup=20, NST=120):
    nb = prep.shape[0]
    def step(i):
        rho = mdl(prep[i % nb].to(dev), mask)
        s = sh[i % nb].to(dev)
        p = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rho), s.unsqueeze(-1)).view(-1).real
        loss = -p.clamp_min(1e-12).log().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    for i in range(warmup): step(i)          # includes compile warmup
    torch.cuda.synchronize(); t = time.time()
    for i in range(warmup, warmup + NST): step(i)
    torch.cuda.synchronize(); dt = time.time() - t
    sps = NST * B / dt
    print(f"{tag:16s} {sps:8,.0f} samples/s | 78M ~ {78e6/sps/60:5.1f} min", flush=True)


m, o = make(); bench("eager", m, o)
m, o = make()
m_c = torch.compile(m)
# reuse bench but with compiled callable
nb = prep.shape[0]
def step(i, mdl):
    rho = mdl(prep[i % nb].to(dev), True)
    s = sh[i % nb].to(dev)
    p = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rho), s.unsqueeze(-1)).view(-1).real
    loss = -p.clamp_min(1e-12).log().mean(); o.zero_grad(); loss.backward(); o.step()
print("compiling (first steps slow)...", flush=True)
try:
    for i in range(25): step(i, m_c)
    torch.cuda.synchronize(); t = time.time()
    for i in range(25, 145): step(i, m_c)
    torch.cuda.synchronize(); dt = time.time() - t
    sps = 120 * B / dt
    print(f"{'compiled':16s} {sps:8,.0f} samples/s | 78M ~ {78e6/sps/60:5.1f} min", flush=True)
except Exception as e:
    print("compile failed:", str(e)[:200], flush=True)
