#!/usr/bin/env bash
# ARC-TPT v2 smoke grid on a deterministic Flower102 subset (200 samples), seed0 ViT-B/16.
# v2 = anchor-relative one-sided bounded barrier (global, non-silent at D=0).
# Post-step diagnostics showed collisions are diffuse/global (not posterior-localized),
# so the decisive question is whether v2 can REPLACE the isotropic Householder term
# without the v1 collapse (v1 replace ECE ~13). subset200 is used only for code-path
# validation and lambda/m bracketing; final conclusions use the full 2463-sample runs.
# Idempotent: existing CSVs are skipped, safe to re-launch / resume detached.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/arc_v2_smoke_Flower102_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}/smoke"
echo "${RUN_ROOT}" > "${ROOT_DIR}/log/latest_arc_v2_smoke_run_root.txt"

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

# same-run O-TPT control (Householder only). Reference on this subset: ~68.0 / 10.75.
run otpt_baseline --run_type tpt_otpt --lambda_term 18

# (1) v2 REPLACE: barrier takes over the Householder role. Bracket lam at two guard bands.
for L in 20 100 300; do
  run "v2replace_m0.05_l${L}" --run_type tpt_otpt --lambda_term 18 \
      --use_arc_v2 --lam_arc "${L}" --arc_m 0.05 --arc_replace_householder
done
for L in 50 200; do
  run "v2replace_m0.10_l${L}" --run_type tpt_otpt --lambda_term 18 \
      --use_arc_v2 --lam_arc "${L}" --arc_m 0.10 --arc_replace_householder
done

# (2) v2 ADDITIVE: Householder floor + barrier (expect small headroom per diagnostics).
run "v2add_m0.05_l100" --run_type tpt_otpt --lambda_term 18 \
    --use_arc_v2 --lam_arc 100 --arc_m 0.05

echo "===== ARC v2 SMOKE SUMMARY $(date +%F_%T) ====="
for f in "${RUN_ROOT}"/smoke/*.csv; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .csv): acc=$(read_acc "$f") top5=$(read_top5 "$f") ece=$(read_ece "$f")"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
