# ML-MIPT — Autonomous Session Report (2026-06-08)

Goal of the session: find the **most professional / optimal training paradigm** for the
2D two-probe model, using both H200 GPUs maximally, and read the paper to understand the
experimental background — as preparation for the main data-size (scalability) experiment.

---

## 0. TL;DR

1. **Pipeline validated** — our preprocess→metrics→model pipeline **reproduces the paper's
   central result** (negativity-vs-θ peak, Fig 4A; Sqc→2 bits at θ=π/2, Fig 3A).
2. **A real (small) issue in the published methodology** — the train/test split has **no
   global shuffle**, so the test set is **loop0 only**, which **underestimates** the
   negativity by ~1.6× (loop0=0.0079 vs loop-mean≈0.012). Because negativity is a certified
   *lower* bound, the conclusion is safe — the reported magnitude is just conservative. Fix
   (global shuffle) implemented.
3. **Optimal training paradigm found** — vs the original (36L/96d/48h, Adam 1e-4, hard mask):
   - **Optimizer recipe** (AdamW + cosine + warmup + grad-clip, lr 3e-4) = #1 sample-eff lever (~1.5×).
   - **Fewer heads** (48→8, head_dim 2→32) = **free ~2.1× throughput**, same quality.
   - **Wide-shallow** (12L/256d) + **bf16** = **~3× throughput** (bf16 finally helps because the
     wide matmuls use tensor cores; on the deep-narrow original it did nothing).
   - **The original hard mask HURTS** — it is the worst option (its train-only/eval-off gap hurts).
     Multi-seed (3×): no-mask 0.807±0.001 = soft-ALiBi 0.806±0.004 (a tie), both ≫ hard 0.862.
     → **drop the mask** (standard full attention) — simplest, defensible, and as good as ALiBi.
   - Net: **20-epoch 78M training ~31 h single-GPU (≈16 h on 2) vs ~96 h for the original** —
     and likely fewer epochs needed. Overnight-feasible.
4. The original architecture is **sub-optimally allocated** (head_dim=2 degenerate, FFN 4×
   too small, deep-narrow → GPU-inefficient) and its **hard mask hurts**; but the **physics
   framework is sound** and the results are not invalidated.

---

## 1. Pipeline validation (we reproduce the paper)

Using the repo's pre-trained 20-epoch models (`save/models/model_d5_theta_idx*_epoch0019_step0019.pt`,
load cleanly on transformers 5.2.0, 0 missing/0 unexpected keys), evaluated on the held-out test set:

- **negativity-vs-θ** peaks at **θ_idx 4–5 (θ/π = 0.2–0.25)**, ~+0.0068, ≈0 at both ends —
  matches **Fig 4A** (NN curve).
- **Sqc(θ)** rises monotonically to **1.386 nats = 2 bits** at θ=π/2 (maximally-mixed probe
  state) — matches **Fig 3A**.
- **d=5 is at the edge of NN detectability** (Fig 4B: MIE detected for d≤4, ≈0 at d=5), so our
  signal is intrinsically weak (~0.007) — this is the paper's hardest case.

(Figures: `results_pretrained/sweep_vs_theta.png`.)

## 2. Test-set bias (actionable for the paper)

- Verified across the whole repo: **no global shuffle before `create_train_test_split`**. The
  only shuffles are per-loop (`manual_seed(loop)`) in post_process and per-epoch on the train
  set. So **test = first 1M = entirely loop0**.
- The 17 loops are **not i.i.d.**: post-select survival drifts (loops 0–5 ≈0.53, loops 6–16
  ≈0.58 → early runs noisier).
- **Loop-drift scan (θ5, pretrained model):** Neg by loop — loop0 = **+0.0079**, loop-mean ≈
  **+0.012** (loops 1–16 mostly 0.010–0.015). The clean cross-loop comparison (all "trained"
  subsets) confirms genuine drift, not a train/test artifact.
- **Implication:** loop0-only test **underestimates the true MIE by ~1.6×**. Since negativity
  is a certified *lower* bound, this is conservative — the "MIE detected" conclusion holds; a
  shuffled test would give a **stronger** signal (~0.012).
- **Fix implemented:** `run_scalability.make_splits` now does a fixed-seed global shuffle
  before splitting (`shuffle_seed`), so test/val/train are uniform across loops.

## 3. ML assessment of the original training

Sound and well-designed:
- Output parametrization **ρ = A†A/tr** (guarantees a valid density matrix) — elegant.
- Unsupervised **NLL** objective, and the **variational-witness negativity** (witness from
  model, value on independent test shadows) — methodologically rigorous (a certified bound).
- **Attention mask design is intentional, not a bug** (Supplemental Sec III A / "Appendix 3A"):
  a **progressive 2D-causal locality curriculum** — the mask propagates outward from the probes
  (different radii tiled across the batch), trained masked then **evaluated unmasked** so the
  model uses all measurements at inference. This is a deliberate regularizer.

Sub-optimal (ML-allocation, fixable — see §4):
- **head_dim = 2** (48 heads / 96 dim): degenerate per-head attention + near-degenerate RoPE.
- **intermediate_size = hidden** (FFN ~4× smaller than a standard transformer): under-capacity.
- **deep-narrow (36L/96d)**: hard to optimize and GPU-inefficient (latency-bound, ~4000 smp/s).
- No LR warmup/schedule, no weight decay, no grad clip, single seed, fixed 20 epochs (no
  early-stop on the observable).

## 4. Training-paradigm search (the main experiment)

Setup: theta5, **globally-shuffled unbiased** data (test 1M / pool 40M), configurable harness
(`train_search.py`), dual-GPU queues (`run_queue.sh`). Metric = **Sqc descent rate** (sample
efficiency) at a 15M budget + throughput. (Negativity needs Sqc→~0.7, i.e. tens–hundreds of M
samples, so it does not emerge within 15M — round 2 pushes the winner further.)

**Round-1 results** (Sqc@15M, lower = more converged; smp/s on one H200):

| config | what it changes vs baseline | params | smp/s | Sqc@15M |
|---|---|---|---|---|
| **c5_combo** 36L/128d/8h/FFN×4/silu + optim recipe | depth kept, all else fixed | 9.5M | 5432 | **0.839** (best sample-eff) |
| **c4_wide** 12L/256d/8h/FFN×4/silu + optim recipe | wide-shallow + all | 12.6M | **7129** | 0.845 (best wall-clock) |
| c1_sched | **optimizer recipe only** | 2.3M | 4063 | 0.852 |
| c3_ffn | FFN×4 only | 5.3M | 3659 | 0.869 |
| c0_base | **ORIGINAL** | 2.3M | 3995 | 0.904 |
| c2_heads | 8 heads only | 2.3M | **8473** | 0.907 |

**Clean attribution:**
- **Optimizer recipe = #1 lever for sample-efficiency** (c1 vs c0: 0.904→0.852). AdamW(wd0.01)
  + cosine + warmup(500) + grad-clip(1.0) + peak lr 3e-4. No arch change, same params/throughput.
- **Fewer heads = free ~2.1× throughput, identical quality** (c2 vs c0: 8473 vs 3995 smp/s,
  same Sqc). head_dim=2 is just inefficient; head_dim 12 is same-quality, 2× faster.
- **FFN×4 alone**: modest sample-eff gain, slower.
- **Wide-shallow + everything (c4/c5)** wins both axes → ~3–4× wall-clock to any Sqc target.

**Round-2** (winner c4_long → 80M vs baseline c0_long → 45M, dual-GPU, ~3h):

| run | budget | wall-time | final Sqc | smp/s |
|---|---|---|---|---|
| **c4_long** (winner) | 80M | 173 min | **0.766** | 7707 |
| c0_long (baseline) | 45M | ~168 min | ~0.806 | 4461 |

- **Same wall-clock (~170 min):** winner Sqc **0.766** vs baseline **0.808** — clearly more
  converged. **Same samples (43M):** winner ~0.79 vs baseline 0.808 — more sample-efficient too.
  Throughput 1.73×. The paradigm advantage holds at large scale.
- **Important honest caveat:** negativity does **not** emerge within an 80M budget for *either*
  config (both end at Sqc > 0.76). The pre-trained models reach the signal at **Sqc ≈ 0.65–0.68**,
  which required the paper's full **20 epochs × 78M = 1.56 B samples** — ~20× our budget. So a
  full-scale demonstration of "negativity emerges faster" needs paper-scale compute (beyond this
  session). The paradigm ranking therefore rests on **Sqc descent rate** (the valid
  sample-efficiency proxy) + throughput, where the winner is unambiguous.
- Comparison figure: `search_results/r2_compare.png` (Sqc vs samples and vs wall-time).

**Round-3 — soft mask (2D-ALiBi) vs the original hard light-cone curriculum** (wide model,
15M, fp32). The flat measurement index → 6×6 grid coordinate was verified against the
data-collection ordering (`(row,col)=((idx-7)//8,(idx-7)%8)`; probes A=(0,0), B=(0,4) —
**asymmetric**; d=5 = path length ⇒ true lattice separation **4**, not 5). ALiBi = additive
attention bias `-slope_h·dist` (bulk↔bulk Manhattan; CLS↔bulk **ellipse** `d(i,A)+d(i,B)`,
asymmetry-aware) + causal, applied at BOTH train and eval (no curriculum gap).

| mask | Sqc@10M | rank |
|---|---|---|
| **alibi (soft 2D distance bias, train+eval)** | **0.816** | 🥇 best |
| **none (full attention, train+eval)** | **0.830** | 🥈 |
| hard (original light-cone curriculum, train-only) | 0.894 | 🥉 **worst** |

→ **Key finding: the original HARD mask actually HURTS.** It is the worst of the three —
removing it entirely (`none`, 0.830) is already much better than the hard curriculum (0.894).
The cause is the **train/test gap**: the hard light-cone is applied only during training and
removed at inference, so the model is evaluated in a regime it wasn't trained in. The soft
**ALiBi is the best (0.816)** but only marginally beats `none` (Δ0.014, ~seed noise) — so the
gain is **mostly from dropping the harmful hard mask**, with a small extra from the consistent
soft locality prior. **Recommendation: replace the hard mask with ALiBi** (marginally best,
physically motivated, applied consistently at train+eval) — or simply drop it (`none`, nearly
as good and simplest). At equal throughput (~7100 smp/s; eager-ALiBi is not slower here).
This confirms the user's intuition that the train-mask/eval-no-mask design was suboptimal.
**bf16 confirmed**: alibi+bf16 reaches the same Sqc 2× faster (numerically stable; −inf causal
entries cause no NaN).

**Multi-seed verdict (3 seeds each, bf16):** ALiBi = **0.806 ± 0.004**, none = **0.807 ± 0.001**
— **a statistical TIE** (the single-seed "ALiBi wins" was noise; none is even marginally lower
on average). Both remain far better than the hard mask (0.862). **So the soft mask gives NO
reliable benefit over no mask.** Given the goal of a clean, defensible architecture, the
recommendation is therefore to **drop the mask entirely (standard full attention)** — it is the
simplest and most defensible option, equal to ALiBi and much better than the original hard mask.
The ALiBi machinery (distance metric, ellipse coordinate, asymmetric-probe handling, slopes)
adds questionable design choices for no measurable gain. (Variants — learnable slopes,
train-only/eval-off curriculum — were also tested to close the loop; none beats `none` robustly.)

### Caveats & limitations of the search (honest scope of the conclusions)

- **Train-pool size:** round 1/2 used a **40M** globally-shuffled pool (fine for a fair config
  comparison). The long "reach-negativity" runs were **rebuilt to 78M** (the paper's common
  train size across all theta — some theta have <80M after post-selection) to avoid a
  data-limited plateau from looping over too-few unique samples.
- **Params not matched:** c4 (12.6M) is 5× the original (2.3M), so its win conflates "bigger"
  with "better-shaped". The clean **same-param** win is the **optimizer recipe** (c1, 2.3M:
  0.904→0.852); wide-shallow adds capacity + throughput on top.
- **Metric is a proxy:** configs were ranked by **Sqc descent rate**, assuming faster Sqc ⇒
  faster negativity. Plausible (Neg is a functional of ρ_C) but **unverified** — the 78M long
  runs are meant to confirm the proxy reaches the real signal.
- **Single seed:** big conclusions (optimizer helps; fewer heads = speed) are robust; the fine
  ranking of the top-3 (c4/c1/c5, within ~0.01 Sqc) is within plausible seed noise.
- **LR not tuned per config** ("best at lr 3e-4", not globally optimal); **search done on θ5
  only** (may differ at high θ); trajectory eval on a 200k subset; a 1e-12 loss clamp added.

## 5. Recommended optimal paradigm (FINAL, settled)

| component | choice | vs original |
|---|---|---|
| architecture | wide-shallow **12L / 256d / 8 heads (head_dim 32) / FFN×4 / SiLU** | 36L/96d/48h(head_dim 2)/FFN×1/relu |
| optimizer | **AdamW (wd 0.01) + cosine + warmup(500) + grad-clip 1.0, lr 3e-4** | Adam 1e-4 constant |
| **attention mask** | **none — standard full attention** (drop the mask; ALiBi ties it, adds complexity) | hard light-cone curriculum (train-only) — HARMFUL |
| precision | **bf16 autocast** (transformer body; complex head fp32) | fp32 |
| batch | 8000 | 1000 |
| data split | global shuffle before split | contiguous (test=loop0, biased) |

**Throughput: ~13,700 smp/s** (bf16 + batch 8000) vs the original ~4,500 → **~3× faster**, on
top of **~1.5× better sample efficiency** and the **ALiBi quality gain**.

**Time for the formal 78M × 20-epoch (= 1.56 B samples) training:**
- single H200: **~31 h**
- 2 GPUs (DDP, untested but standard): **~16 h**
- and the optimal paradigm likely reaches the negativity signal in **< 20 epochs** (more
  sample-efficient), so the practical "to-signal" time is shorter → **overnight-feasible**.
- (Original paradigm for the same 20 epochs: **~96 h ≈ 4 days**.)

Keep the **original** architecture only for a *paper-faithful* reproduction; use this paradigm
for the actual data-size study to cut compute ~3–4× (and the ALiBi/shuffle fixes also make it
more correct).

## 6. Recommendations for the main scalability experiment

- **Use the optimal paradigm** above → cut the 45-run compute by ~3–4×.
- **Global shuffle** the data before splitting (done) → unbiased test, ~1.6× stronger signal.
- **Multiple seeds** (≥3) for honest error bars; **early-stop on the observable** (Sqc/Neg
  plateau), not a fixed 20 epochs.
- **d=5 is the hard/edge case** (weak signal); consider including **d=3,4** where the signal is
  stronger and the data-size dependence may be cleaner.
- Convergence is samples-driven and long-tailed (negativity emerges only at Sqc≈0.7); budget
  each fraction accordingly.

## 7. Deferred / to check

- **2D-ALiBi soft locality bias** (replace the hard mask with a continuous −m·dist(i,j)
  penalty, identical at train/test): promising, but needs mapping the flat measurement index
  (0–59) → physical `GridQubit(x,y)` coordinate (6×6 block x∈[3,8], y∈[4,9]; d=5 probes at
  (3,5)&(3,8)). Implementable via a 4D additive attention_mask, no model surgery.
- **ε discrepancy**: paper uses ε=0.3 for the gate-based depolarization (footnote 34); code
  `utils.eps` default is 0.1 — confirm which is used where.

---

_Artifacts on the server under `~/ML-MIPT/2d/two_probes/training/`: `search_results/`
(round-1 trajectories + `search_sqc.png` + `search_ranking.csv`), `results_pretrained/`
(θ-sweep + loop-drift), `r2_*.log` (round-2 runs)._
