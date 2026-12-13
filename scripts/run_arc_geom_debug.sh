#!/usr/bin/env bash
# Geometry diagnostic for ARC-TPT (subset200 Flower102, seed0 ViT-B/16).
# Compares class-text Gram deformation D = G - G0 under two conditions:
#   (A) O-TPT baseline  : lambda_term 18 (Householder ON)
#   (B) pure TPT        : lambda_term 0  (Householder OFF, entropy only)
# The entry dumps per-sample geometry JSONL when ARC_GEOM_DEBUG is set; this
# script then aggregates them. Read-only w.r.t. method behavior (env-gated).
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
GPU_ID="${GPU_ID:-0}"
ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
RUN_ROOT="${ROOT_DIR}/log/arc_geom_debug_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${RUN_ROOT}"

BASE=(--test_sets Flower102 --seed 0 -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)
SUB=(--max_test_samples 200 --run_type tpt_otpt)

run_cond() {
  local tag="$1"; local lam="$2"
  local jsonl="${RUN_ROOT}/${tag}.jsonl"
  local log="${RUN_ROOT}/${tag}.log"
  rm -f "${jsonl}"
  echo "[START] ${tag} (lambda_term=${lam})"
  ARC_GEOM_DEBUG="${jsonl}" "${PYTHON_BIN}" "${ENTRY}" "${DATA_ROOT}" \
      "${BASE[@]}" "${SUB[@]}" --lambda_term "${lam}" \
      --csv_log "${RUN_ROOT}/${tag}.csv" > "${log}" 2>&1
  echo "[OK]    ${tag} jsonl_lines=$(wc -l < "${jsonl}")"
}

run_cond otpt_lam18 18
run_cond puretpt_lam0 0

"${PYTHON_BIN}" - "${RUN_ROOT}" <<'PY'
import json, sys, glob, os
run_root = sys.argv[1]
keys = ["g0_max","g_max","g0_mean","g_mean","delta_max","delta_min",
        "frac_pos","collision_mse","separation_mse"]
for path in sorted(glob.glob(os.path.join(run_root, "*.jsonl"))):
    rows = [json.loads(l) for l in open(path)]
    name = os.path.basename(path).replace(".jsonl","")
    print("\n==== %s  (n=%d samples) ====" % (name, len(rows)))
    for k in keys:
        vals = [r[k] for r in rows]
        print("  %-16s mean=%.6f  max=%.6f" % (k, sum(vals)/len(vals), max(vals)))
    # pair-level: show the strongest new collisions and inherent close pairs (last sample)
    last = rows[-1]
    print("  top G0 (inherent close) pairs [i,j,g0,g,delta]:")
    for p in last["top_g0_pairs"]:
        print("    ", ["%d"%p[0], "%d"%p[1], "%.4f"%p[2], "%.4f"%p[3], "%+.4f"%p[4]])
    print("  top delta (new collision) pairs [i,j,g0,g,delta]:")
    for p in last["top_delta_pairs"]:
        print("    ", ["%d"%p[0], "%d"%p[1], "%.4f"%p[2], "%.4f"%p[3], "%+.4f"%p[4]])
print("\n[DIAG] finished")
PY
echo "[LOOP] finished RUN_ROOT=${RUN_ROOT}"
