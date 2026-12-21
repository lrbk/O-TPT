#!/usr/bin/env bash
# ARC-TPT v3 multi-dataset FULL driver (DTD / Pets), seed0 ViT-B/16.
#
# Generic extension of run_arc_v3_full.sh: same idempotent csv-skip logic,
# same tag -> args mapping, plus a zero-shot control (--tta_steps 0) and
# optional full-posterior dumps (DUMP_POST=1, rep1 only) for offline
# ZAEC / SaLS head-to-head and flip analysis.
#
#   GPU_ID=0 DATASET=DTD  REPS=3 DUMP_POST=1 \
#     TAG_LIST="zeroshot otpt_baseline v3_b0.1" bash scripts/run_arc_v3_multidata.sh
#   GPU_ID=1 DATASET=Pets REPS=3 DUMP_POST=1 \
#     TAG_LIST="zeroshot otpt_baseline v3_b0.1" bash scripts/run_arc_v3_multidata.sh
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
REPS="${REPS:-3}"
DATASET="${DATASET:-DTD}"
DUMP_POST="${DUMP_POST:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_v3_multi_${DATASET}_seed${SEED}_gpu${GPU_ID}}"
mkdir -p "${RUN_ROOT}/full" "${RUN_ROOT}/post"

BASE=(--test_sets "${DATASET}" --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

# tag -> extra args
cfg_args() {
  case "$1" in
    zeroshot)      echo "--run_type tpt_otpt --lambda_term 18 --tta_steps 0" ;;
    otpt_baseline) echo "--run_type tpt_otpt --lambda_term 18" ;;
    otpt_2step)    echo "--run_type tpt_otpt --lambda_term 18 --tta_steps 2" ;;
    otpt_lr8.35)   echo "--run_type tpt_otpt --lambda_term 18 --lr 0.00835" ;;
    v3_b0)         echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0 --arc_v3_gate entropy" ;;
    v3_b0.02)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.02 --arc_v3_gate entropy" ;;
    v3_b0.05)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.05 --arc_v3_gate entropy" ;;
    v3_b0.1)       echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy" ;;
    v3_b0.25)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.25 --arc_v3_gate entropy" ;;
    v3_b0.5)       echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.5 --arc_v3_gate entropy" ;;
    floor_b0.1)    echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_mode floor" ;;
    viewgate_b0.1) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_mode viewgate" ;;
    emclean)      echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate none --arc_v3_mode em_clean" ;;
    reset_lr0.5)   echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.0005" ;;
    reset_lr1)     echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.001" ;;
    reset_lr2.5)   echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.0025" ;;
    reset_lr5)     echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 0.1 --arc_v3_gate entropy --arc_v3_reset_opt --arc_v3_lr 0.005" ;;
    *) echo "" ;;
  esac
}

ALL_TAGS=(zeroshot otpt_baseline v3_b0.1)
TAG_LIST="${TAG_LIST:-${ALL_TAGS[*]}}"

run() {
  local tag="$1"; local rep="$2"; shift 2
  local csv="${RUN_ROOT}/full/${tag}_rep${rep}.csv"
  local log="${RUN_ROOT}/full/${tag}_rep${rep}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${DATASET} ${tag} rep${rep} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) gpu${GPU_ID} ${DATASET} ${tag} rep${rep}/${REPS}"
  local dump_envs=()
  if [ "${DUMP_POST}" = "1" ] && [ "${rep}" = "1" ]; then
    dump_envs=(ARC_CAL_DEBUG="${RUN_ROOT}/post/${tag}_rep1.jsonl" ARC_POST_DEBUG=1)
    rm -f "${RUN_ROOT}/post/${tag}_rep1.jsonl"
  fi
  # shellcheck disable=SC2086
  if env "${dump_envs[@]}" "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
    echo "[OK]    ${DATASET} ${tag} rep${rep} acc=$(read_acc "${csv}") top5=$(read_top5 "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${DATASET} ${tag} rep${rep} (see ${log})"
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

echo "===== ARC v3 MULTI SUMMARY ${DATASET} gpu${GPU_ID} $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/full/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
