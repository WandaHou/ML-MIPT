#!/bin/bash
# Wait for the multi-seed (alibi vs none, 3+3) to finish, then launch the mask variants:
#   GPU0: alibi_learn (learnable slopes)  seeds 0,1
#   GPU1: alibi_curr  (soft bias train-only / eval-off)  seeds 0,1
cd ~/ML-MIPT/2d/two_probes/training
for i in $(seq 1 150); do
  a=$(grep -c DONE ~/seed_alibi.log 2>/dev/null); n=$(grep -c DONE ~/seed_none.log 2>/dev/null)
  [ "${a:-0}" -ge 3 ] && [ "${n:-0}" -ge 3 ] && break
  sleep 20
done
echo "multi-seed done ($(date +%H:%M:%S)), launching variants"
WIDE="N_LAYER=12 N_EMBD=256 N_HEAD=8 FFN_MULT=4 ACT=silu OPT=adamw LR=3e-4 SCHED=cosine WARMUP=500 WD=0.01 GCLIP=1.0 BUDGET=15000000 EVAL_EVERY=500 AMP=1"
nohup edencode run --profile dev -- bash -c "cd ~/ML-MIPT/2d/two_probes/training && for S in 0 1; do CFG_NAME=alibilearn_s\$S $WIDE MASK=alibi_learn SEED=\$S CUDA_VISIBLE_DEVICES=0 python3 -u train_search.py; done" > ~/var_learn.log 2>&1 &
nohup edencode run --profile dev -- bash -c "cd ~/ML-MIPT/2d/two_probes/training && for S in 0 1; do CFG_NAME=alibicurr_s\$S $WIDE MASK=alibi_curr SEED=\$S CUDA_VISIBLE_DEVICES=1 python3 -u train_search.py; done" > ~/var_curr.log 2>&1 &
echo "variants launched ($(date +%H:%M:%S))"
