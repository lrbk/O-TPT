#!/usr/bin/env bash
# Round B' chain for GPU1 (replaces run_arc_v3c_chain.sh on gpu1): after the
# Flower102 posterior dumps, run the cross-dataset controls that matter for
# the momentum confound (v3_b0 = zero-gradient momentum step, otpt_2step,
# otpt_lr8.35 = O-TPT at 1.67x lr), with posterior dumps, then the default-off
# phase-2 variants.
#
#   GPU_ID=1 setsid nohup bash scripts/run_arc_v3c_chain1.sh > log/chain1.driver.log 2>&1 < /dev/null &
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export GPU_ID="${GPU_ID:-1}"
LOG="${ROOT_DIR}/log"

while [ ! -f "${LOG}/arc_v3_multi_Flower102_seed0_gpu1/full/otpt_2step_rep1.csv" ]; do sleep 60; done
echo "[CHAIN] Flower102 dumps finished on gpu${GPU_ID}, starting round B' $(date +%F_%T)"

DATASET=DTD  REPS=3 DUMP_POST=1 TAG_LIST="v3_b0 otpt_2step otpt_lr8.35" bash scripts/run_arc_v3_multidata.sh
DATASET=Pets REPS=3 DUMP_POST=1 TAG_LIST="v3_b0 otpt_2step otpt_lr8.35" bash scripts/run_arc_v3_multidata.sh
REPS=3 TAG_LIST="floor_b0.1 viewgate_b0.1" bash scripts/run_arc_v3_full.sh
DATASET=DTD  REPS=3 TAG_LIST="floor_b0.1 viewgate_b0.1 reset_lr2.5 reset_lr5" bash scripts/run_arc_v3_multidata.sh
DATASET=Pets REPS=3 TAG_LIST="floor_b0.1 viewgate_b0.1 reset_lr2.5 reset_lr5" bash scripts/run_arc_v3_multidata.sh
echo "[CHAIN] finished gpu${GPU_ID} $(date +%F_%T)"
