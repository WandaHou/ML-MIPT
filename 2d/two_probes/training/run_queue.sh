#!/bin/bash
# run_queue.sh <gpu> <cfg_name> [cfg_name ...]
# Runs the named configs sequentially on the given GPU.
GPU=$1; shift
cd ~/ML-MIPT/2d/two_probes/training
export CUDA_VISIBLE_DEVICES=$GPU
BUDGET=${BUDGET:-15000000}
for name in "$@"; do
  echo "===== [GPU$GPU] $name START $(date +%H:%M:%S) ====="
  case $name in
    c0_base)  CENV="N_LAYER=36 N_EMBD=96  N_HEAD=48 FFN_MULT=1 ACT=relu OPT=adam  LR=1e-4 SCHED=const" ;;
    c1_sched) CENV="N_LAYER=36 N_EMBD=96  N_HEAD=48 FFN_MULT=1 ACT=relu OPT=adamw LR=3e-4 SCHED=cosine WARMUP=500 WD=0.01 GCLIP=1.0" ;;
    c2_heads) CENV="N_LAYER=36 N_EMBD=96  N_HEAD=8  FFN_MULT=1 ACT=relu OPT=adam  LR=1e-4 SCHED=const" ;;
    c3_ffn)   CENV="N_LAYER=36 N_EMBD=96  N_HEAD=48 FFN_MULT=4 ACT=relu OPT=adam  LR=1e-4 SCHED=const" ;;
    c4_wide)  CENV="N_LAYER=12 N_EMBD=256 N_HEAD=8  FFN_MULT=4 ACT=silu OPT=adamw LR=3e-4 SCHED=cosine WARMUP=500 WD=0.01 GCLIP=1.0" ;;
    c5_combo) CENV="N_LAYER=36 N_EMBD=128 N_HEAD=8  FFN_MULT=4 ACT=silu OPT=adamw LR=3e-4 SCHED=cosine WARMUP=500 WD=0.01 GCLIP=1.0" ;;
    *) echo "unknown config $name"; continue ;;
  esac
  env CFG_NAME=$name $CENV BUDGET=$BUDGET python3 -u train_search.py
  echo "===== [GPU$GPU] $name END $(date +%H:%M:%S) ====="
done
echo "===== [GPU$GPU] QUEUE DONE $(date +%H:%M:%S) ====="
