#!/usr/bin/env bash
# ARC-TPT full Flower102 (2463 samples), seed0 ViT-B/16.
#
# Auto-chained: first WAITS for the subset200 smoke driver to finish, then runs
# a frozen, focused full set that covers:
#   * same-day O-TPT Householder control (lambda_term 18, no ARC)
#   * additive ARC lambda curve at beta=0 (collision-only): 100 / 1000 / 3000
#   * additive ARC with mild separation term: beta=0.1, lambda=100
#   * pure-ARC replacement ablation (no Householder): beta=0.1, lambda=1000
# Goal: hold O-TPT Acc (~69.27) while pushing ECE below the 3.42 baseline.
#
# Idempotent: per-tag CSVs on disk are skipped; launch with `bash script.sh`.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
SMOKE_LOG="${SMOKE_LOG:-${ROOT_DIR}/log/arc_smoke_driver.log}"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_full_Flower102_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}/full"
echo "${RUN_ROOT}" > "${ROOT_DIR}/log/latest_arc_full_run_root.txt"

# --- wait for the smoke driver to finish (non-invasive marker polling) ---
echo "[WAIT] $(date +%F_%T) polling smoke finish marker: ${SMOKE_LOG}"
while ! grep -q "\[LOOP\] finished" "${SMOKE_LOG}" 2>/dev/null; do sleep 20; done
echo "[WAIT] smoke finished at $(date +%F_%T); starting full ARC queue"

BASE=(--test_sets Flower102 --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

read_ece()  { awk -F, '$1=="ECE."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_acc()  { awk -F, '$1=="Accuracy"{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }
read_top5() { awk -F, '$1=="Top-5 acc."{gsub(/\r/,"",$2);print $2}' "$1" | head -1; }

# run TAG EXTRA_ARGS...
run() {
  local tag="$1"; shift
  local csv="${RUN_ROOT}/full/${tag}.csv"
  local log="${RUN_ROOT}/full/${tag}.log"
  if [ -f "${csv}" ]; then echo "[SKIP] ${tag} (csv exists)"; return; fi
  echo "[START] $(date +%F_%T) ${tag}"
  if "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" "${BASE[@]}" --csv_log "${csv}" "$@" > "${log}" 2>&1; then
    echo "[OK]    ${tag} acc=$(read_acc "${csv}") top5=$(read_top5 "${csv}") ece=$(read_ece "${csv}")"
  else
    echo "[FAIL]  ${tag} (see ${log})"
  fi
}

# same-day O-TPT Householder control
run otpt_baseline --run_type tpt_otpt --lambda_term 18

# additive ARC: Householder floor + anti-collision; beta=0 collision-only lambda curve
for L in 100 1000 3000; do
  run "arc_add_b0.0_l${L}" --run_type tpt_otpt --lambda_term 18 \
      --use_arc --lam_arc "${L}" --arc_beta 0.0
done

# additive ARC with a light separation penalty (beta ablation at fixed lambda)
run arc_add_b0.1_l100 --run_type tpt_otpt --lambda_term 18 \
    --use_arc --lam_arc 100 --arc_beta 0.1

# pure-ARC replacement ablation (Householder removed; isolates ARC alone)
run arc_replace_b0.1_l1000 --run_type tpt_otpt --lambda_term 18 \
    --use_arc --lam_arc 1000 --arc_beta 0.1 --arc_replace_householder

echo "===== ARC FULL SUMMARY $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/full/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
