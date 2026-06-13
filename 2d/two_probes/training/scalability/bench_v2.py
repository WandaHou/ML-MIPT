"""Throughput sweep: batch size x precision, to find the fastest faithful config.
bf16 autocast is applied ONLY to the real-valued transformer body; the complex
rho assembly + loss stay fp32. Run:  CUDA_VISIBLE_DEVICES=1 python3 bench_v2.py
"""
import time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from TFM import LlamaPredictor

dev = "cuda"
N = 4_000_000
prep0 = torch.load("../data/theta0/all_prepseq_theta=0.pt", weights_only=True)[:N]
prep0 = torch.cat([prep0 + 1, torch.zeros(prep0.shape[0], 1, dtype=prep0.dtype)], -1)
sh0 = torch.load("../data/theta0/all_shadow_state_theta=0.pt", weights_only=True)[:N]

mdl = LlamaPredictor(36, 5, 96, 36, 48, 3, 0.0).to(dev)
opt = torch.optim.Adam(mdl.parameters(), 1e-4)


def fwd(ids, mask, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        am = mdl.att_msk.unsqueeze(0).expand((ids.shape[0] + mdl.att_msk.shape[0] - 1)//mdl.att_msk.shape[0], -1, -1).flatten(0,1)[:ids.shape[0]].to(ids.device) if mask else None
        h = mdl.GPT(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
        out = mdl.ffn(h)
    out = out[:, -1, :].float().view(-1, 2, 16)
    A = (out[:, 0] + 1j * out[:, 1]).view(-1, 4, 4)
    rho = A.mH @ A
    rho = rho / torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)
    return rho


def run(batch, amp, mask=True, NST=80):
    prep = prep0.view(-1, batch, prep0.shape[-1])
    sh = sh0.view(-1, batch, 4)
    nb = prep.shape[0]
    def step(i):
        rho = fwd(prep[i % nb].to(dev), mask, amp)        # complex64
        s = sh[i % nb].to(dev).to(torch.complex64)         # complex64 loss path
        p = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rho), s.unsqueeze(-1)).view(-1).real
        loss = -p.clamp_min(1e-12).log().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    for i in range(6): step(i)
    torch.cuda.synchronize(); t = time.time()
    for i in range(6, 6 + NST): step(i)
    torch.cuda.synchronize(); dt = time.time() - t
    sps = NST * batch / dt
    print(f"batch={batch:5d} amp={amp!s:5}  {sps:8,.0f} samples/s  | "
          f"78M epoch ~ {78e6/sps/60:5.1f} min  | mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB",
          flush=True)
    torch.cuda.reset_peak_memory_stats()


for batch in (1000, 4000, 8000):
    for amp in (False, True):
        try:
            run(batch, amp)
        except RuntimeError as e:
            print(f"batch={batch} amp={amp}: {str(e)[:80]}", flush=True)
