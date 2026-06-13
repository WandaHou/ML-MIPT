"""Throughput of the WIDE optimal model (12L/256d/8h/FFN4/silu) under bf16 vs fp32
and across batch sizes. Unlike the deep-narrow original (latency-bound, bf16 useless),
the wide model has large matmuls that should benefit from tensor cores.
bf16 autocast wraps only the real transformer body; the complex head + loss stay fp32→c64.
NOTE: if sharing a GPU with a running job, absolute smp/s is depressed but the
bf16/fp32 RATIO is still informative.
  CUDA_VISIBLE_DEVICES=1 python3 bench_wide.py
"""
import time, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import LlamaConfig, LlamaForCausalLM
import TFM

dev = "cuda"
N = 1_000_000
sd = "data/theta5_search"
prep0 = torch.load(f"{sd}/test_prepseq.pt", weights_only=True)[:N]
prep0 = torch.cat([prep0 + 1, torch.zeros(prep0.shape[0], 1, dtype=prep0.dtype)], -1)
sh0 = torch.load(f"{sd}/test_shadow.pt", weights_only=True)[:N]
_tmp = TFM.LlamaPredictor(36, 5, 12, 1, 2, 3, 0.0); ATT = _tmp.att_msk.clone().to(dev); del _tmp

cfg = LlamaConfig(vocab_size=3, hidden_size=256, intermediate_size=1024, num_hidden_layers=12,
                  num_attention_heads=8, hidden_act="silu", max_position_embeddings=36,
                  bos_token_id=0, eos_token_id=0, pad_token_id=0, attention_dropout=0.0)
GPT = LlamaForCausalLM(cfg).to(dev)
ffn = torch.nn.Linear(256, 32).to(dev)
opt = torch.optim.AdamW(list(GPT.parameters()) + list(ffn.parameters()), lr=3e-4)
print(f"wide model params: {sum(p.numel() for p in list(GPT.parameters())+list(ffn.parameters()))/1e6:.1f}M", flush=True)


def fwd(ids, amp):
    B = ids.shape[0]
    am = ATT.unsqueeze(0).expand(math.ceil(B / ATT.shape[0]), -1, -1).flatten(0, 1)[:B]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h = GPT(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
        out = ffn(h)
    out = out[:, -1, :].float().view(-1, 2, 16)
    A = (out[:, 0] + 1j * out[:, 1]).view(-1, 4, 4)
    rho = A.mH @ A
    return rho / torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)


def run(batch, amp, NST=60):
    prep = prep0[: (N // batch) * batch].view(-1, batch, prep0.shape[-1])
    sh = sh0[: (N // batch) * batch].view(-1, batch, 4).to(torch.complex64)
    nb = prep.shape[0]
    def step(i):
        rho = fwd(prep[i % nb].to(dev), amp)
        s = sh[i % nb].to(dev)
        p = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rho), s.unsqueeze(-1)).view(-1).real
        loss = -p.clamp_min(1e-12).log().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    for i in range(6): step(i)
    torch.cuda.synchronize(); t = time.time()
    for i in range(6, 6 + NST): step(i)
    torch.cuda.synchronize(); dt = time.time() - t
    sps = NST * batch / dt
    print(f"batch={batch:5d} amp={amp!s:5}  {sps:9,.0f} smp/s | 1.56B(20ep×78M) ~ {1.56e9/sps/3600:5.1f} h "
          f"| mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    torch.cuda.reset_peak_memory_stats(); return sps


res = {}
for batch in (1000, 4000, 8000):
    for amp in (False, True):
        try: res[(batch, amp)] = run(batch, amp)
        except RuntimeError as e: print(f"batch={batch} amp={amp}: {str(e)[:70]}", flush=True)
print("\n=== bf16 speedup ratio ===", flush=True)
for batch in (1000, 4000, 8000):
    if (batch, False) in res and (batch, True) in res:
        print(f"  batch {batch}: bf16/fp32 = {res[(batch,True)]/res[(batch,False)]:.2f}x", flush=True)
