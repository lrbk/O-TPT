#!/usr/bin/env bash
# Round C chain for GPU0. Started alongside run_arc_v3c_chain0.sh and
# self-triggered when the reset-lr scan is done (csv exists -> skip keeps every
# step idempotent):
#   1. Flower102 posterior dump of the lr control, for the sample-by-sample
#      test of "v3 with beta=0 == O-TPT at 1.67x lr"
#      (python scripts/compare_posteriors.py <v3_b0 dump> <otpt_lr8.35 dump>)
#   2. emclean control: phase 2 = entropy minimization on the original view
#      (same extra step, no zero-shot target)
#   3. seeds 1/2 of the three Flower102 headline configs, one run per seed
#
#   GPU_ID=0 setsid nohup bash scripts/run_arc_v3c_chain2.sh > log/chain2.driver.log 2>&1 < /dev/null &
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export GPU_ID="${GPU_ID:-0}"
LOG="${ROOT_DIR}/log"

while [ ! -f "${LOG}/arc_v3_full_Flower102_seed0_gpu0/full/reset_lr5_rep3.csv" ]; do sleep 60; done
echo "[CHAIN] round B' finished on gpu${GPU_ID}, starting round C $(date +%F_%T)"

DATASET=Flower102 REPS=1 DUMP_POST=1 TAG_LIST="otpt_lr8.35" bash scripts/run_arc_v3_multidata.sh
REPS=3 TAG_LIST="emclean" bash scripts/run_arc_v3_full.sh
for SEED in 1 2; do
  SEED="${SEED}" REPS=1 TAG_LIST="otpt_baseline v3_b0" bash scripts/run_arc_v3_full.sh
  SEED="${SEED}" REPS=1 TAG=otpt_lr8.35 \
    EXTRA="--run_type tpt_otpt --lambda_term 18 --lr 0.00835" bash scripts/run_raw.sh
done
echo "[CHAIN] finished gpu${GPU_ID} $(date +%F_%T)"
