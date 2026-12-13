#!/usr/bin/env bash
# Next-stage autonomous queue, auto-chained after the corrected A-TPT full run.
#
# It first WAITS (non-invasive polling on the previous driver's finish marker),
# then runs two fixed, frozen full-Flower102 (seed0, ViT-B/16) sweeps:
#   (1) A-TPT paper lambda sweep  {5,10,20,40}  (lam=80 already done; hypothesis:
#       80 over-diversifies and hurts Acc, smaller lambda should recover Acc while
#       keeping the now-fixed low ECE).
#   (2) trust-region ctx sweep    {0.001,0.003,0.03,0.1} (independent winning line;
#       lam=0.01 = d10 ECE 3.44 already measured, used as the center reference).
#
# Idempotent: a per-tag CSV already on disk is skipped, so re-launching / resuming
# never duplicates work. All functions live in this file; launch with `bash script.sh`
# (never `bash -c`) so detached sub-shells keep every definition.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
PREV_LOG="${PREV_LOG:-${ROOT_DIR}/log/atpt_paper_fix_Flower102_seed0_20261208_171254/driver.full.log}"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/next_queue_Flower102_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}/full"
echo "${RUN_ROOT}" > "${ROOT_DIR}/log/latest_next_queue_run_root.txt"

# --- wait for the previous A-TPT driver to finish (product-file/marker signal) ---
echo "[WAIT] $(date +%F_%T) polling previous driver finish marker: ${PREV_LOG}"
while ! grep -q "\[LOOP\] finished" "${PREV_LOG}" 2>/dev/null; do sleep 20; done
echo "[WAIT] previous driver finished at $(date +%F_%T); starting next queue"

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

# (1) A-TPT official per-class angular term, lambda sweep (paper impl, tau=0.99999)
for L in 5 10 20 40; do
  run "atpt_paper_l${L}" --run_type tpt_otpt --lambda_term 18 \
      --use_atpt --atpt_impl paper --lam_atpt "${L}" --atpt_tau 0.99999
done

# (2) trust-region ctx sweep (Householder lambda 18 retained; drift penalty only)
for L in 0.001 0.003 0.03 0.1; do
  run "trust_ctx_l${L}" --run_type tpt_otpt --lambda_term 18 \
      --use_trust_region --lam_trust_region "${L}" --trust_region_mode ctx
done

# --- summary ---
echo "===== NEXT QUEUE SUMMARY $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/full/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
