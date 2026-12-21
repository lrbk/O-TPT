#!/usr/bin/env bash
# Generic Flower102 (2463 samples, seed0 ViT-B/16) driver for ad-hoc argument
# sets. Same output convention as run_arc_v3_full.sh
# (log/arc_v3_full_Flower102_seed0_gpu{N}/full/<tag>_rep<N>.csv, csv exists ->
# skip), so summarize_arc_v3.py picks the results up like any other tag.
#
#   GPU_ID=0 REPS=3 TAG=otpt_lr8.35 \
#     EXTRA="--run_type tpt_otpt --lambda_term 18 --lr 0.00835" \
#     bash scripts/run_raw.sh
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
REPS="${REPS:-3}"
DATASET="${DATASET:-Flower102}"
TAG="${TAG:?set TAG}"
EXTRA="${EXTRA:?set EXTRA}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_v3_full_${DATASET}_seed${SEED}_gpu${GPU_ID}}"
mkdir -p "${RUN_ROOT}/full"

BASE=(--test_sets "${DATASET}" --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

for rep in $(seq 1 "${REPS}"); do
  csv="${RUN_ROOT}/full/${TAG}_rep${rep}.csv"
  log="${RUN_ROOT}/full/${TAG}_rep${rep}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${TAG} rep${rep} (csv exists)"; continue; fi
  echo "[START] $(date +%F_%T) gpu${GPU_ID} ${TAG} rep${rep}/${REPS} args=${EXTRA}"
  # shellcheck disable=SC2086
  if "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" ${EXTRA} > "${log}" 2>&1; then
    echo "[OK]    ${TAG} rep${rep} acc=$(read_acc "${csv}") top5=$(read_top5 "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${TAG} rep${rep} (see ${log})"
  fi
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
