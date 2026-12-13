#!/usr/bin/env bash
# Official A-TPT repo end-to-end reproduction on OUR shared Flower102 (2463 test samples).
# Goal: decide whether the paper numbers (TPT 69.00/13.50, A-TPT 69.22/3.61) reproduce with
# the authors' own code in our environment, isolating "our port/base gap" vs "data/env gap".
# Runs from inside the cloned official repo (_ref_ATPT) so its relative data/data_splits path resolves.
set -uo pipefail

REF_DIR="${REF_DIR:-/mlx_devbox/users/zhuziheng.15/playground/_ref_ATPT}"
DATA_ROOT="${DATA_ROOT:-/mlx_devbox/users/zhuziheng.15/playground/O-TPT/dataset}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
GPU_ID="${GPU_ID:-0}"
RUN_ROOT="${RUN_ROOT:-/mlx_devbox/users/zhuziheng.15/playground/O-TPT/log/official_repro_Flower102_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}"
echo "${RUN_ROOT}" > /mlx_devbox/users/zhuziheng.15/playground/O-TPT/log/latest_official_repro_run_root.txt
cd "${REF_DIR}"
export MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

COMMON=("${DATA_ROOT}" --test_sets Flower102 -a ViT-B/16 -b 64 --gpu 0 --tpt --ctx_init a_photo_of_a)

# run TAG SCRIPT EXTRA_ARGS...
run() {
  local tag="$1" script="$2"; shift 2
  local log="${RUN_ROOT}/${tag}.log"
  if [ -f "${RUN_ROOT}/${tag}.done" ]; then echo "[SKIP] ${tag}"; return; fi
  echo "[START] $(date +%F_%T) ${tag}"
  if "${PYTHON_BIN}" "${script}" "${COMMON[@]}" "$@" > "${log}" 2>&1; then
    touch "${RUN_ROOT}/${tag}.done"
    echo "[OK]    ${tag}: $(grep -E '^acc:|^ece:' "${log}" | tr '\n' ' ')"
  else
    echo "[FAIL]  ${tag} (see ${log})"
  fi
}

# 1) official pure TPT (paper TPT reference 69.00 / 13.50)
run official_tpt     tpt_classification.py  --run_type tpt
# 2) official A-TPT (paper A-TPT reference 69.22 / 3.61), fine-grained lambda=80, tau=0.99999
run official_atpt_l80 atpt_classification.py --run_type tpt_atpt --lambda_term 80 --tau_term 0.99999

echo "===== OFFICIAL REPRO SUMMARY $(date +%F_%T) ====="
for t in official_tpt official_atpt_l80; do
  echo "## ${t}: $(grep -E '^acc:|^ece:' "${RUN_ROOT}/${t}.log" 2>/dev/null | tr '\n' ' ')"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
