#!/usr/bin/env bash
# ARC-TPT v3 subset200 SMOKE driver -- code-path validation only, NOT for
# parameter selection (conclusions require the full 2463 runs).
#
# v3 = uncertainty-gated zero-shot posterior KL conservation:
#   L = H(p_aug) + lambda*Householder + beta * g * KL(p_ad || p_zs)
#
# Split the four configs across the two idle H20s:
#   GPU_ID=0 TAG_LIST="smoke_baseline smoke_v3_b1"  bash scripts/run_arc_v3_smoke.sh
#   GPU_ID=1 TAG_LIST="smoke_v3_b5 smoke_v3_b10"    bash scripts/run_arc_v3_smoke.sh
#
# Idempotent: per-tag CSVs on disk are skipped.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_v3_smoke_Flower102_seed${SEED}_gpu${GPU_ID}}"
mkdir -p "${RUN_ROOT}/smoke"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" \
      --tpt --ctx_init a_photo_of_a --max_test_samples 200)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

# tag -> extra args
cfg_args() {
  case "$1" in
    smoke_baseline) echo "--run_type tpt_otpt --lambda_term 18" ;;
    smoke_v3_b1)    echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 1.0 --arc_v3_gate entropy" ;;
    smoke_v3_b5)    echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 5.0 --arc_v3_gate entropy" ;;
    smoke_v3_b10)   echo "--run_type tpt_otpt --lambda_term 18 --use_arc_v3 --lam_arc_v3 10.0 --arc_v3_gate entropy" ;;
    *) echo "" ;;
  esac
}

ALL_TAGS=(smoke_baseline smoke_v3_b1 smoke_v3_b5 smoke_v3_b10)
TAG_LIST="${TAG_LIST:-${ALL_TAGS[*]}}"

run() {
  local tag="$1"; shift
  local csv="${RUN_ROOT}/smoke/${tag}.csv"
  local log="${RUN_ROOT}/smoke/${tag}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${tag} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) gpu${GPU_ID} ${tag}"
  local dbg_env=()
  case "${tag}" in
    smoke_v3_*) dbg_env=(ARC_V3_DEBUG="${RUN_ROOT}/smoke/${tag}.v3.jsonl") ;;
  esac
  # shellcheck disable=SC2086
  if env "${dbg_env[@]}" "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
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

echo "===== ARC v3 SMOKE SUMMARY (gpu${GPU_ID}) $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/smoke/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
