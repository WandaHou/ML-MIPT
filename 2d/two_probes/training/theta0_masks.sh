#!/bin/bash
# Wait for the theta5 variants to finish AND the theta0 search data to be built,
# then run the mask comparison AT THETA0 (where the probe is most local — the user's
# "learn to ignore most tokens" regime): alibi vs none vs hard. Frequent early eval.
cd ~/ML-MIPT/2d/two_probes/training
for i in $(seq 1 200); do
  l=$(grep -c DONE ~/var_learn.log 2>/dev/null); c=$(grep -c DONE ~/var_curr.log 2>/dev/null)
  d=0; grep -q "done ->" ~/build_theta0.log 2>/dev/null && d=1
  [ "${l:-0}" -ge 2 ] && [ "${c:-0}" -ge 2 ] && [ "$d" -eq 1 ] && break
  sleep 20
done
echo "ready ($(date +%H:%M:%S)): launching theta0 mask comparison"
WIDE="N_LAYER=12 N_EMBD=256 N_HEAD=8 FFN_MULT=4 ACT=silu OPT=adamw LR=3e-4 SCHED=cosine WARMUP=500 WD=0.01 GCLIP=1.0 BUDGET=15000000 EVAL_EVERY=250 AMP=1 DATADIR=data/theta0_search"
nohup edencode run --profile dev -- bash -c "cd ~/ML-MIPT/2d/two_probes/training && CFG_NAME=t0_alibi $WIDE MASK=alibi SEED=0 CUDA_VISIBLE_DEVICES=0 python3 -u train_search.py" > ~/t0_alibi.log 2>&1 &
nohup edencode run --profile dev -- bash -c "cd ~/ML-MIPT/2d/two_probes/training && for M in none hard; do CFG_NAME=t0_\$M $WIDE MASK=\$M SEED=0 CUDA_VISIBLE_DEVICES=1 python3 -u train_search.py; done" > ~/t0_none_hard.log 2>&1 &
echo "theta0 masks launched ($(date +%H:%M:%S))"
