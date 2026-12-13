#!/usr/bin/env bash
# Corrected A-TPT validation (official per-class angular term), Flower102 seed0 ViT-B/16.
# Faithful port of official A-TPT repo atpt_classification.py L259-269:
#   --atpt_impl paper --lam_atpt 80 --atpt_tau 0.99999  (lambda from scripts/test_tpt_atpt_fg.sh)
# Includes an O-TPT baseline control evaluated under the same code/day for a clean A/B.
# Idempotent: existing CSVs are skipped, so it is safe to re-launch / resume detached.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
MODE="${MODE:-all}"   # smoke | full | all
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/atpt_paper_fix_Flower102_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}/smoke" "${RUN_ROOT}/full"
echo "${RUN_ROOT}" > "${ROOT_DIR}/log/latest_atpt_paper_run_root.txt"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)
# Official corrected A-TPT (lambda_term 18 is inert here: use_atpt bypasses the Householder branch)
ATPT_PAPER=(--run_type tpt_otpt --lambda_term 18 --use_atpt --atpt_impl paper --lam_atpt 80 --atpt_tau 0.99999)
OTPT_BASE=(--run_type tpt_otpt --lambda_term 18)

read_ece() { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc() { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

run() {
  local stage="$1" tag="$2"; shift 2
  local csv="${RUN_ROOT}/${stage}/${tag}.csv"
  local log="${RUN_ROOT}/${stage}/${tag}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${stage}/${tag} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) ${stage}/${tag}"
  local sub=()
  [ "${stage}" = "smoke" ] && sub=(--max_test_samples 200)
  if "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" "${sub[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
    echo "[OK]    ${stage}/${tag} acc=$(read_acc "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${stage}/${tag} (see ${log})"
  fi
}

if [ "${MODE}" = "smoke" ] || [ "${MODE}" = "all" ]; then
  run smoke atpt_paper_l80 "${ATPT_PAPER[@]}"
fi
if [ "${MODE}" = "full" ] || [ "${MODE}" = "all" ]; then
  run full atpt_paper_l80 "${ATPT_PAPER[@]}"
  run full otpt_baseline  "${OTPT_BASE[@]}"
fi

echo "[LOOP] finished at $(date +%F_%T) MODE=${MODE} RUN_ROOT=${RUN_ROOT}"
