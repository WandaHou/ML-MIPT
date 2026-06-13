#!/bin/bash
# Wait for the 78M pool rebuild to finish, then relaunch both long runs on it.
cd ~/ML-MIPT/2d/two_probes/training
for i in $(seq 1 120); do grep -q "done ->" ~/rebuild78.log 2>/dev/null && break; sleep 5; done
echo "pool rebuilt, launching long runs on 78M"
nohup edencode run --profile dev -- bash -c 'cd ~/ML-MIPT/2d/two_probes/training && CFG_NAME=c4_xlong N_LAYER=12 N_EMBD=256 N_HEAD=8 FFN_MULT=4 ACT=silu OPT=adamw LR=3e-4 SCHED=cosine WARMUP=500 WD=0.01 GCLIP=1.0 BUDGET=200000000 EVAL_EVERY=2000 CUDA_VISIBLE_DEVICES=0 python3 -u train_search.py' > ~/x_c4.log 2>&1 &
nohup edencode run --profile dev -- bash -c 'cd ~/ML-MIPT/2d/two_probes/training && CFG_NAME=c0_xlong N_LAYER=36 N_EMBD=96 N_HEAD=48 FFN_MULT=1 ACT=relu OPT=adam LR=1e-4 SCHED=const BUDGET=150000000 EVAL_EVERY=2000 CUDA_VISIBLE_DEVICES=1 python3 -u train_search.py' > ~/x_c0.log 2>&1 &
echo "both relaunched on 78M pool"
