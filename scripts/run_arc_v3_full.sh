#!/usr/bin/env bash
# ARC-TPT v3 FULL Flower102 (2463 samples), seed0 ViT-B/16.
#
# v3 = uncertainty-gated zero-shot posterior KL conservation:
#   L = H(p_aug) + lambda*Householder + beta * g * KL(p_ad || p_zs)
#
# Generic, idempotent full-run driver. Split configs across the two idle H20s
# with GPU_ID + TAG_LIST; REPS controls run-to-run repeats (CUDA noise sigma
# ~0.06 ECE, hard conclusions need >=3):
#   GPU_ID=0 TAG_LIST="otpt_baseline v3_b0.5" REPS=3 bash scripts/run_arc_v3_full.sh
#   GPU_ID=1 TAG_LIST="v3_b1 v3_b2"             REPS=3 bash scripts/run_arc_v3_full.sh
#
# Hard goal: Acc ~69.2 (within noise of O-TPT) with mean ECE significantly
# below the same-protocol O-TPT baseline (~3.5). Conclusions come only from
# these full-run CSVs, never from subset200.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
REPS="${REPS:-3}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_v3_full_Flower102_seed${SEED}_gpu${GPU_ID}}"
mkdir -p "${RUN_ROOT}/full"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

# tag -> extra args
cfg_args() {
  case "$1" in
    otpt_baseline) echo "--run_type tpt_otpt --lambda_term 18" ;;
    v3_b0)         echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0 --arc_v3_gate entropy" ;;
    v3_b0.1)       echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy" ;;
    v3_b0.25)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.25 --arc_v3_gate entropy" ;;
    v3_b0.02)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.02 --arc_v3_gate entropy" ;;
    v3_b0.05)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.05 --arc_v3_gate entropy" ;;
    v3_b0.5)       echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.5 --arc_v3_gate entropy" ;;
    v3_b1)         echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 1.0 --arc_v3_gate entropy" ;;
    v3_b5)         echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 5.0 --arc_v3_gate entropy" ;;
    v3_b10)        echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 10.0 --arc_v3_gate entropy" ;;
    v3_b0.5_linear) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.5 --arc_v3_gate linear" ;;
    v3_b0.5_nogate) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.5 --arc_v3_gate none" ;;
    # controls: two full O-TPT steps (same extra update, no anchor gradient)
    otpt_2step)    echo "--run_type tpt_otpt --lambda_term 18 --tta_steps 2" ;;
    # phase-2 objective variants (default-off switches, same beta / gate as v3_b0.1)
    floor_b0.1)    echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_mode floor" ;;
    viewgate_b0.1) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_mode viewgate" ;;
    emclean)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate none --arc_v3_mode em_clean" ;;
    # clean AdamW state in phase 2; step size = arc_v3_lr * gate (beta is inert under Adam)
    reset_lr0.5)   echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.0005" ;;
    reset_lr1)     echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.001" ;;
    reset_lr2.5)   echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.0025" ;;
    reset_lr5)     echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.005" ;;
    *) echo "" ;;
  esac
}

ALL_TAGS=(otpt_baseline v3_b0.25 v3_b0.5 v3_b1)
TAG_LIST="${TAG_LIST:-${ALL_TAGS[*]}}"

run() {
  local tag="$1"; local rep="$2"; shift 2
  local csv="${RUN_ROOT}/full/${tag}_rep${rep}.csv"
  local log="${RUN_ROOT}/full/${tag}_rep${rep}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${tag} rep${rep} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) gpu${GPU_ID} ${tag} rep${rep}/${REPS}"
  # shellcheck disable=SC2086
  if "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
    echo "[OK]    ${tag} rep${rep} acc=$(read_acc "${csv}") top5=$(read_top5 "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${tag} rep${rep} (see ${log})"
  fi
}

for tag in ${TAG_LIST}; do
  args="$(cfg_args "${tag}")"
  [ -z "${args}" ] && { echo "[WARN] unknown tag ${tag}, skipped"; continue; }
  for rep in $(seq 1 "${REPS}"); do
    # shellcheck disable=SC2086
    run "${tag}" "${rep}" ${args}
  done
done

echo "===== ARC v3 FULL SUMMARY (gpu${GPU_ID}) $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/full/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
