#!/usr/bin/env bash
# ARC-TPT smoke grid on a deterministic Flower102 subset (200 samples), seed0 ViT-B/16.
# Goal: bracket a useful lam_arc range and pick the asymmetry coeff beta before
# committing to full 2463-sample runs. Two code paths are exercised:
#   * additive (main): O-TPT Householder (lambda_term 18) + ARC on top
#   * replace (ablation): ARC replaces the Householder penalty entirely
# Idempotent: existing CSVs are skipped, safe to re-launch / resume detached.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_smoke_Flower102_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}/smoke"
echo "${RUN_ROOT}" > "${ROOT_DIR}/log/latest_arc_smoke_run_root.txt"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)
SUB=(--max_test_samples 200)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

# run TAG EXTRA_ARGS...
run() {
  local tag="$1"; shift
  local csv="${RUN_ROOT}/smoke/${tag}.csv"
  local log="${RUN_ROOT}/smoke/${tag}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${tag} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) ${tag}"
  if "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" "${SUB[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
    echo "[OK]    ${tag} acc=$(read_acc "${csv}") top5=$(read_top5 "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${tag} (see ${log})"
  fi
}

# same-day subset200 O-TPT control (Householder only, no ARC)
run otpt_baseline --run_type tpt_otpt --lambda_term 18

# (1) additive ARC: Householder floor + anchor-relative anti-collision
for BETA in 0.0 0.1; do
  for L in 10 100 1000 3000; do
    run "arc_add_b${BETA}_l${L}" --run_type tpt_otpt --lambda_term 18 \
        --use_arc --lam_arc "${L}" --arc_beta "${BETA}"
  done
done

# (2) pure-ARC replacement ablation (one beta, two lambda) to verify that branch
for L in 100 1000; do
  run "arc_replace_b0.1_l${L}" --run_type tpt_otpt --lambda_term 18 \
      --use_arc --lam_arc "${L}" --arc_beta 0.1 --arc_replace_householder
done

echo "===== ARC SMOKE SUMMARY $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/smoke/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
