#!/usr/bin/env bash
# Official-code A-TPT lambda sweep on OUR Flower102 (2463), pure authors' code.
# lambda=80 already measured (65.90/4.28); sweep smaller lambdas to decide whether the
# paper headline (69.22/3.61) is reachable at all with released code by retuning lambda.
set -uo pipefail

REF_DIR="${REF_DIR:-/mlx_devbox/users/zhuziheng.15/playground/_ref_ATPT}"
DATA_ROOT="${DATA_ROOT:-/mlx_devbox/users/zhuziheng.15/playground/O-TPT/dataset}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
GPU_ID="${GPU_ID:-0}"
RUN_ROOT="${RUN_ROOT:-/mlx_devbox/users/zhuziheng.15/playground/O-TPT/log/official_lambda_sweep_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}"
echo "${RUN_ROOT}" > /mlx_devbox/users/zhuziheng.15/playground/O-TPT/log/latest_official_sweep_run_root.txt
cd "${REF_DIR}"
export MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

COMMON=("${DATA_ROOT}" --test_sets Flower102 -a ViT-B/16 -b 64 --gpu 0 --tpt --ctx_init a_photo_of_a --run_type tpt_atpt --tau_term 0.99999)

for L in 5 10 20 40; do
  tag="official_atpt_l${L}"
  log="${RUN_ROOT}/${tag}.log"
  if [ -f "${RUN_ROOT}/${tag}.done" ]; then echo "[SKIP] ${tag}"; continue; fi
  echo "[START] $(date +%F_%T) ${tag}"
  if "${PYTHON_BIN}" atpt_classification.py "${COMMON[@]}" --lambda_term "${L}" > "${log}" 2>&1; then
    touch "${RUN_ROOT}/${tag}.done"
    echo "[OK]    ${tag}: $(grep -E '^acc:|^ece:' "${log}" | tr '\n' ' ')"
  else
    echo "[FAIL]  ${tag} (see ${log})"
  fi
done

echo "===== OFFICIAL LAMBDA SWEEP SUMMARY $(date +%F_%T) ====="
for L in 5 10 20 40; do
  echo "## lambda=${L}: $(grep -E '^acc:|^ece:' "${RUN_ROOT}/official_atpt_l${L}.log" 2>/dev/null | tr '\n' ' ')"
done
echo "[LOOP] finished at $(date +%F_%T) RUN_ROOT=${RUN_ROOT}"
