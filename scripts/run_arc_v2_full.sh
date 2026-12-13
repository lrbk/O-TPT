#!/usr/bin/env bash
# ARC-TPT v2 full Flower102 (2463 samples), seed0 ViT-B/16.
#
# v2 = anchor-relative one-sided bounded barrier. Generic, idempotent full-run
# driver. Select configs with the TAG_LIST env (space separated) and the GPU with
# GPU_ID so the two idle H20s can process disjoint groups in parallel:
#   GPU_ID=0 TAG_LIST="otpt_baseline v2replace_m0.05_l300 v2replace_m0.10_l400" bash scripts/run_arc_v2_full.sh
#   GPU_ID=1 TAG_LIST="v2replace_m0.10_l200 v2add_m0.05_l100"              bash scripts/run_arc_v2_full.sh
#
# Hard goal: match O-TPT Acc (~69.2) while pushing ECE below the same-protocol
# baseline (3.33). Conclusions come from these full-run CSVs, not subset200.
# Idempotent: per-tag CSVs on disk are skipped.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_v2_full_Flower102_seed${SEED}_gpu${GPU_ID}}"
mkdir -p "${RUN_ROOT}/full"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

# tag -> extra args
cfg_args() {
  case "$1" in
    otpt_baseline)        echo "--run_type tpt_otpt --lambda_term 18" ;;
    v2replace_m0.05_l300) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v2 --lam_arc 300 --arc_m 0.05 --arc_replace_householder" ;;
    v2replace_m0.10_l200) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v2 --lam_arc 200 --arc_m 0.10 --arc_replace_householder" ;;
    v2replace_m0.10_l400) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v2 --lam_arc 400 --arc_m 0.10 --arc_replace_householder" ;;
    v2add_m0.05_l100)     echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v2 --lam_arc 100 --arc_m 0.05" ;;
    *) echo "" ;;
  esac
}

ALL_TAGS=(otpt_baseline v2replace_m0.05_l300 v2replace_m0.10_l200 v2replace_m0.10_l400 v2add_m0.05_l100)
TAG_LIST="${TAG_LIST:-${ALL_TAGS[*]}}"

run() {
  local tag="$1"; shift
  local csv="${RUN_ROOT}/full/${tag}.csv"
  local log="${RUN_ROOT}/full/${tag}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${tag} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) gpu${GPU_ID} ${tag}"
  # shellcheck disable=SC2086
  if "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
    echo "[OK]    ${tag} acc=$(read_acc "${csv}") top5=$(read_top5 "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${tag} (see ${log})"
  fi
}

for tag in ${TAG_LIST}; do
  args="$(cfg_args "${tag}")"
  [ -z "${args}" ] && { echo "[WARN] unknown tag ${tag}, skipped"; continue; }
  # shellcheck disable=SC2086
  run "${tag}" ${args}
done

echo "===== ARC v2 FULL SUMMARY (gpu${GPU_ID}) $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/full/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
