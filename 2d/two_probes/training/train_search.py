"""
Configurable training harness for the training-paradigm search.
Trains ONE config on the shuffled theta5 search subset, logging Sqc & negativity
vs samples-seen and wall-time, so configs can be compared on convergence speed and
final signal-to-noise. Config via env vars (see DEFAULTS). Reuses the paper's
eig-based metrics (utils) and the d=5 light-cone mask (from TFM).

  CFG_NAME=c0_baseline N_LAYER=36 N_EMBD=96 N_HEAD=48 FFN_MULT=1 ACT=relu \
  OPT=adam LR=1e-4 SCHED=const MASK=hard BUDGET=15000000 \
  CUDA_VISIBLE_DEVICES=0 python3 train_search.py
"""
import os, sys, time, math, json
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import LlamaConfig, LlamaForCausalLM
from utils import bSqc, Neg, Sa, shuffle
import TFM

dtype = torch.complex128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- config from env --------
def E(k, d): return os.environ.get(k, d)
CFG = E("CFG_NAME", "c0_baseline")
N_LAYER = int(E("N_LAYER", "36")); N_EMBD = int(E("N_EMBD", "96")); N_HEAD = int(E("N_HEAD", "48"))
FFN_MULT = int(E("FFN_MULT", "1")); ACT = E("ACT", "relu")
OPT = E("OPT", "adam"); LR = float(E("LR", "1e-4")); WD = float(E("WD", "0.0"))
SCHED = E("SCHED", "const"); WARMUP = int(E("WARMUP", "0")); GCLIP = float(E("GCLIP", "0"))
MASK = E("MASK", "hard"); BUDGET = int(E("BUDGET", "15000000"))
AMP = E("AMP", "0") == "1"                                   # bf16 autocast on the transformer body
batch = int(E("BATCH", "1000")); eval_every = int(E("EVAL_EVERY", "500")); eval_tb = int(E("EVAL_TB", "200"))
d = 5
SEED = int(E("SEED", "0"))                                  # controls model init + per-epoch shuffle
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
out_dir = "search_results"; os.makedirs(out_dir, exist_ok=True)

# d=5 light-cone mask, taken verbatim from TFM (incl. appended CLS-ones column)
_tmp = TFM.LlamaPredictor(36, 5, 12, 1, 2, 3, 0.0); ATT = _tmp.att_msk.clone(); del _tmp

# ---- 2D grid coordinates for the soft-locality (ALiBi) mask ----
# m-index -> 6x6 grid (row,col), VERIFIED against the data-collection ordering
# (all_qubits = np.unique(...) sorts by GridQubit(x,y); each device row has 6 system
#  qubits at consecutive m-indices, spaced 8 apart, the 2 in-between are ancillas).
#   m-index 7  = GridQubit(3,4) = grid (0,0) = probe A
#   m-index 11 = GridQubit(3,8) = grid (0,4) = probe B   (ASYMMETRIC: A at corner, B not)
#   d=5 is the path length (#sites) -> actual lattice separation is 4, not 5.
_PREP_BASE = [7,8,9,10,11,12, 15,16,17,18,19,20, 23,24,25,26,27,28,
              31,32,33,34,35,36, 39,40,41,42,43,44, 47,48,49,50,51,52]
_PROBE_D5 = [7, 11]
_prep_idx = [p for p in _PREP_BASE if p not in _PROBE_D5]    # 34 bulk positions, in sequence order
def _coord(ix): return ((ix - 7) // 8, (ix - 7) % 8)
_BULK_COORDS = [_coord(p) for p in _prep_idx]                # 34 (row,col)
_PROBE_COORDS = [_coord(p) for p in _PROBE_D5]               # [(0,0),(0,4)]


def _alibi_dist(verbose=False):
    """distance (35,35) and causal (35,35). bulk<->bulk Manhattan; CLS(idx 34)<->bulk
    ellipse ℓ(i)=d(i,A)+d(i,B) (asymmetry-aware)."""
    bulk = torch.tensor(_BULK_COORDS, dtype=torch.float32)
    A = torch.tensor(_PROBE_COORDS[0], dtype=torch.float32)
    B = torch.tensor(_PROBE_COORDS[1], dtype=torch.float32)
    S = 35
    dist = torch.zeros(S, S)
    dist[:34, :34] = (bulk[:, None, :] - bulk[None, :, :]).abs().sum(-1)
    ell = (bulk - A).abs().sum(-1) + (bulk - B).abs().sum(-1)
    dist[34, :34] = ell; dist[:34, 34] = ell
    causal = torch.triu(torch.full((S, S), float("-inf")), diagonal=1)
    if verbose:
        print(f"  ALiBi: probes A={_PROBE_COORDS[0]} B={_PROBE_COORDS[1]} (sep={int((A-B).abs().sum())}); "
              f"ell range [{ell.min():.0f},{ell.max():.0f}]; bulk-bulk max {dist[:34,:34].max():.0f}", flush=True)
    return dist, causal


def _default_slopes(n_head):
    return torch.tensor([2 ** (-8 * (h + 1) / n_head) for h in range(n_head)], dtype=torch.float32)


class SearchPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = LlamaConfig(vocab_size=3, hidden_size=N_EMBD, intermediate_size=FFN_MULT * N_EMBD,
                          num_hidden_layers=N_LAYER, num_attention_heads=N_HEAD, hidden_act=ACT,
                          max_position_embeddings=36, bos_token_id=0, eos_token_id=0, pad_token_id=0,
                          attention_dropout=0.0)
        if MASK.startswith("alibi") or MASK == "none":
            cfg._attn_implementation = "eager"               # alibi: additive 4D bias; none: avoid SDPA+bf16 blowup
        self.GPT = LlamaForCausalLM(cfg)
        self.ffn = nn.Linear(N_EMBD, 32)
        self.register_buffer("att", ATT)
        if MASK.startswith("alibi"):                         # alibi / alibi_learn / alibi_curr
            dist, causal = _alibi_dist(verbose=True)
            self.register_buffer("alibi_dist", dist); self.register_buffer("alibi_causal", causal)
            ls = _default_slopes(N_HEAD).log()
            if MASK == "alibi_learn":
                self.log_slopes = nn.Parameter(ls)           # LEARNABLE per-head locality scale
            else:
                self.register_buffer("log_slopes", ls)

    def _alibi(self):
        slopes = self.log_slopes.exp()                       # (H,) positive
        return (-slopes[:, None, None] * self.alibi_dist[None] + self.alibi_causal[None]).unsqueeze(0)

    def forward(self, measure, is_train):
        B = measure.shape[0]; am = None
        if MASK == "hard" and is_train:                      # hard light-cone curriculum: train only
            am = self.att.unsqueeze(0).expand(math.ceil(B / self.att.shape[0]), -1, -1)
            am = am.flatten(0, 1)[:B].to(measure.device)
        elif MASK in ("alibi", "alibi_learn"):               # soft bias: train AND eval (fixed or learnable)
            am = self._alibi().expand(B, -1, -1, -1)
        elif MASK == "alibi_curr":                           # soft bias as curriculum: train only, eval full
            am = self._alibi().expand(B, -1, -1, -1) if is_train else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            h = self.GPT(input_ids=measure, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            out = self.ffn(h)
        out = out[:, -1, :].float().view(-1, 2, 16)
        A = (out[:, 0] + 1j * out[:, 1]).view(-1, 4, 4)
        rho = A.mH @ A
        rho = rho / torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)
        return rho.to(dtype)


# -------- data (shuffled, unbiased) --------
sd = E("DATADIR", "data/theta5_search")                     # set to data/theta{i}_search for other theta
def load(split):
    p = torch.load(f"{sd}/{split}_prepseq.pt", weights_only=True)
    p = torch.cat([p + 1, torch.zeros(p.shape[0], 1, dtype=p.dtype)], -1)
    s = torch.load(f"{sd}/{split}_shadow.pt", weights_only=True)
    r = torch.load(f"{sd}/{split}_rhoS.pt", weights_only=True)
    return p, s, r
print(f"[{CFG}] loading data ...", flush=True)
pp, ps, pr = load("pool"); tp, ts, tr = load("test")
S = pp.shape[-1]
n_pool = pp.shape[0]
tp = tp[: eval_tb * batch].view(-1, batch, S); ts = ts[: eval_tb * batch].view(-1, batch, 4)
tr = tr[: eval_tb * batch].view(-1, batch, 4, 4)

mdl = SearchPredictor().to(device)
nparam = sum(p.numel() for p in mdl.parameters())
opt = (torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD) if OPT == "adamw"
       else torch.optim.Adam(mdl.parameters(), lr=LR))
total_steps = BUDGET // batch
def lr_at(step):
    if SCHED == "cosine":
        if step < WARMUP: return step / max(1, WARMUP)
        prog = (step - WARMUP) / max(1, total_steps - WARMUP)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return 1.0
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
print(f"[{CFG}] {N_LAYER}L/{N_EMBD}d/{N_HEAD}h (head_dim {N_EMBD//N_HEAD}) FFN×{FFN_MULT} {ACT} | "
      f"{OPT} lr{LR} {SCHED} wd{WD} clip{GCLIP} mask={MASK} amp={AMP} | params {nparam:,} | budget {BUDGET/1e6:.0f}M", flush=True)


@torch.no_grad()
def evaluate():
    mdl.eval(); negs, sqcs = [], []
    for j in range(tp.shape[0]):
        rhoC = mdl(tp[j].to(device), False)
        negs.append(Neg(tr[j].to(device), rhoC).cpu()); sqcs.append(bSqc(tr[j].to(device), rhoC).cpu())
    mdl.train()
    neg = torch.cat(negs); sqc = torch.cat(sqcs)
    return neg.mean().item(), (neg.std() / neg.numel() ** 0.5).item(), sqc.mean().item()


traj = []
step = 0; t0 = time.time()
pool_b = (pp[: (n_pool // batch) * batch].view(-1, batch, S),
          ps[: (n_pool // batch) * batch].view(-1, batch, 4),
          pr[: (n_pool // batch) * batch].view(-1, batch, 4, 4))
nb = pool_b[0].shape[0]
stop = False
for epoch in range(1000):
    seq, sh, rh = pool_b
    flat = shuffle(seq.reshape(-1, S), sh.reshape(-1, 4), rh.reshape(-1, 4, 4))
    seq, sh, rh = (f.view(o.shape) for f, o in zip(flat, pool_b))
    mdl.train()
    for i in range(nb):
        rhoC = mdl(seq[i].to(device), True)              # is_train=True
        s = sh[i].to(device)
        probs = torch.bmm(torch.bmm(s.conj().unsqueeze(1), rhoC), s.unsqueeze(-1)).view(-1).real
        loss = -probs.clamp_min(1e-12).log().mean()
        opt.zero_grad(); loss.backward()
        if GCLIP > 0: torch.nn.utils.clip_grad_norm_(mdl.parameters(), GCLIP)
        opt.step(); sched.step(); step += 1
        if step % eval_every == 0:
            nm, ne, qm = evaluate()
            wall = time.time() - t0
            traj.append((step, step * batch, wall, qm, nm, ne))
            print(f"[{CFG}] step {step:6d} {step*batch/1e6:5.1f}M {wall/60:5.1f}min "
                  f"| Sqc {qm:.4f} | Neg {nm:+.4f}±{ne:.4f} | {step*batch/wall:.0f} smp/s", flush=True)
            torch.save({"config": {k: E(k, "") for k in ["CFG_NAME","N_LAYER","N_EMBD","N_HEAD","FFN_MULT","ACT","OPT","LR","SCHED","WARMUP","WD","GCLIP","MASK","BUDGET"]},
                        "nparam": nparam, "traj": traj}, f"{out_dir}/{CFG}.pt")
        if step * batch >= BUDGET: stop = True; break
    if stop: break

print(f"[{CFG}] DONE {step*batch/1e6:.1f}M samples in {(time.time()-t0)/60:.1f}min | "
      f"final Sqc {traj[-1][3]:.4f} Neg {traj[-1][4]:+.4f}", flush=True)
