#!/bin/bash
# Single-GPU pretrained sweep: for each remaining theta, download the zip, build
# ONLY loop0 (--loops 1, which contains the first-1M test split), evaluate the
# pretrained 20-epoch model, save the result, then clean up the bulky data.
# Reconstructs the full negativity-vs-theta curve from the saved models.
pip install -q gdown 2>/dev/null
cd ~/ML-MIPT/2d/two_probes/training
export CUDA_VISIBLE_DEVICES=0

declare -A IDS=(
  [1]=1FkmkrUNE4q2tXbBx3LuSaPNOYos9h9hP
  [2]=1ecJxqdAfQbQctV_dkePTB7XEqeQe8QzG
  [3]=15h0s2dYdniW3myUzvdAM8PLFJY10tfs0
  [4]=1aRFZWNyUdY0_190lfW7S4dtdUnj8i9xd
  [6]=1ww9Yu1bHHehOd8UNbwf3kq81cOHTdg3A
  [7]=1tQtKt286iMMmX4ySDhmm8JH_rteD5I2n
  [8]=1coskWLfZQpjRgsVUzDRhfhjPhZW8hhAZ
  [9]=1qwYlsobqsLfl_6kxukOJBn-FJ16VReFD
  [10]=16GcRh2vVuIAIbzCd1Eh8UM7ZjQDcqu7Y
)

for t in 1 2 3 4 6 7 8 9 10; do
  echo "========== THETA $t ($(date +%H:%M:%S)) =========="
  if [ ! -f "results_pretrained/pretrained_theta=$t.pt" ]; then
    if [ ! -f "data/theta$t/all_prepseq_theta=$t.pt" ]; then
      gdown "${IDS[$t]}" -O "data_zips/d5_theta$t.zip" 2>&1 | tail -1
      python3 -u post_process.py --zip "data_zips/d5_theta$t.zip" --theta "$t" --d 5 \
        --out "data/theta$t" --loops 1 2>&1 | tail -2
    fi
    THETA_IDX=$t python3 -u eval_pretrained.py 2>&1 | grep -E "Negativity|Sqc|Sa |Coherent|loss|missing"
    # cleanup bulky raw + tensors, keep only the small result
    rm -f "data_zips/d5_theta$t.zip" "data/theta$t"/all_*.pt
  else
    echo "  already done, skipping"
  fi
done
echo "========== SWEEP DONE ($(date +%H:%M:%S)) =========="
