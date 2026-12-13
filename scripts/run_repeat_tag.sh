#!/usr/bin/env bash
# Repeat a single full-Flower102 config R times to measure run-to-run CUDA noise
# (cudnn.benchmark is nondeterministic). Uses the same tag->args map as
# run_arc_v2_full.sh. Each repetition writes to its own dir; nothing is skipped.
#   GPU_ID=0 REPEAT_TAG=otpt_baseline REPS=3 bash scripts/run_repeat_tag.sh
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
TAG="${REPEAT_TAG:?set REPEAT_TAG}"
REPS="${REPS:-3}"
OUT_ROOT="${ROOT_DIR}/log/repeat_${TAG}_seed${SEED}_$(date +%Y%m%d_%H%M%S)_gpu${GPU_ID}"
mkdir -p "${OUT_ROOT}"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

cfg_args() {
  case "$1" in
    otpt_baseline)        echo "--run_type tpt_otpt --lambda_term 18" ;;
    v2add_m0.05_l100)     echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v2 --lam_arc 100 --arc_m 0.05" ;;
    v2replace_m0.10_l200) echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v2 --lam_arc 200 --arc_m 0.10 --arc_replace_householder" ;;
    *) echo "" ;;
  esac
}
ARGS="$(cfg_args "${TAG}")"
[ -z "${ARGS}" ] && { echo "unknown tag ${TAG}"; exit 1; }

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

for r in $(seq 1 "${REPS}"); do
  csv="${OUT_ROOT}/rep${r}.csv"; log="${OUT_ROOT}/rep${r}.log"
  echo "[START] ${TAG} rep${r}/${REPS} gpu${GPU_ID} $(date +%F_%T)"
  # shellcheck disable=SC2086
  "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" ${ARGS} > "${log}" 2>&1
  echo "[OK] rep${r} acc=$(read_acc "${csv}") ece=$(read_ece "${csv}")"
done
echo "===== REPEAT SUMMARY ${TAG} gpu${GPU_ID} ====="
for f in "${OUT_ROOT}"/*.csv; do echo "$(basename "$f"): acc=$(read_acc "$f") ece=$(read_ece "$f")"; done
echo "[LOOP] finished ${OUT_ROOT}"
