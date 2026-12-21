#!/usr/bin/env bash
# Round B' chain for GPU0 (replaces run_arc_v3c_chain.sh on gpu0 after the
# v3_b0 control showed the Flower102 gain is reproduced by a zero-gradient
# momentum step): the learning-rate control comes first.
#
#   AdamW with beta1=0.9, beta2=0.999: phase 1 from a clean state updates
#   lr*sign(g1) per coordinate; a second step with zero gradient updates
#   0.67*lr*sign(g1). So "v3 with beta=0" should equal O-TPT with lr*1.67.
#
#   GPU_ID=0 setsid nohup bash scripts/run_arc_v3c_chain0.sh > log/chain0.driver.log 2>&1 < /dev/null &
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export GPU_ID="${GPU_ID:-0}"
LOG="${ROOT_DIR}/log"

while [ ! -f "${LOG}/arc_v3_full_Flower102_seed0_gpu0/full/otpt_2step_rep3.csv" ]; do sleep 60; done
echo "[CHAIN] round A finished on gpu${GPU_ID}, starting round B' $(date +%F_%T)"

REPS=3 TAG=otpt_lr8.35 EXTRA="--run_type tpt_otpt --lambda_term 18 --lr 0.00835" bash scripts/run_raw.sh
REPS=3 TAG=otpt_lr10   EXTRA="--run_type tpt_otpt --lambda_term 18 --lr 0.01"    bash scripts/run_raw.sh
TAG_LIST="reset_lr0.5 reset_lr1 reset_lr2.5 reset_lr5" REPS=3 bash scripts/run_arc_v3_full.sh
echo "[CHAIN] finished gpu${GPU_ID} $(date +%F_%T)"
