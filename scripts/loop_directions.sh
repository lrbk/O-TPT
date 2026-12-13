#!/usr/bin/env bash
# Autonomous direction loop for O-TPT improvement.
# Stage 1: fixed direction queue on a deterministic 200-sample subset (smoke).
# Gate   : rank smoke configs by ECE, keep baseline + top N.
# Stage 2: full Flower102 runs for the selected configs.
# Designed to run detached (setsid+nohup) on a GPU worker; survives logout.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/mlx_devbox/users/zhuziheng.15/playground/miniconda3/envs/otpt/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/dataset}"
DATASET="${DATASET:-Flower102}"
SEED="${SEED:-0}"
GPU_ID="${GPU_ID:-0}"
SUBSET="${SUBSET:-200}"
TOP_N="${TOP_N:-5}"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/log/loop_directions_${DATASET}_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}/smoke/csv" "${RUN_ROOT}/smoke/stdout" "${RUN_ROOT}/full/csv" "${RUN_ROOT}/full/stdout"
MANIFEST="${RUN_ROOT}/manifest.tsv"
[ -f "${MANIFEST}" ] || printf 'stage\tstatus\ttag\tentry\tacc\ttop5\tece\tcsv\n' > "${MANIFEST}"

ATPT_ENTRY="${ROOT_DIR}/otpt_classification_atpt.py"
NCSEM_ENTRY="${ROOT_DIR}/otpt_classification_nc_sem.py"
BASE_ARGS=(--test_sets "${DATASET}" --seed "${SEED}" -a ViT-B/16 -b 64 --gpu "${GPU_ID}" --tpt --ctx_init a_photo_of_a)

# read_metric CSV KEY -> prints value
read_metric() {
  local csv="$1" key="$2"
  [ -f "${csv}" ] || { echo ""; return; }
  awk -F, -v k="${key}" '$1==k {gsub(/\r/,"",$2); print $2}' "${csv}" | head -1
}

# run_job STAGE TAG ENTRY EXTRA_ARGS...
run_job() {
  local stage="$1" tag="$2" entry="$3"; shift 3
  local extra=("$@")
  local csv="${RUN_ROOT}/${stage}/csv/${tag}.csv"
  local stdout="${RUN_ROOT}/${stage}/stdout/${tag}.log"
  if [ -f "${csv}" ]; then
    echo "[SKIP] ${stage}/${tag} (csv exists)"
    return
  fi
  local subset_args=()
  [ "${stage}" = "smoke" ] && subset_args=(--max_test_samples "${SUBSET}")
  echo "[START] $(date +%H:%M:%S) ${stage}/${tag}"
  if "${PYTHON_BIN}" "${entry}" "${DATA_ROOT}" "${BASE_ARGS[@]}" "${subset_args[@]}" \
       --csv_log "${csv}" "${extra[@]}" > "${stdout}" 2>&1; then
    printf '%s\tOK\t%s\t%s\t%s\t%s\t%s\t%s\n' "${stage}" "${tag}" "$(basename "${entry}")" \
      "$(read_metric "${csv}" Accuracy)" "$(read_metric "${csv}" 'Top-5 acc.')" \
      "$(read_metric "${csv}" ECE.)" "${csv}" >> "${MANIFEST}"
    echo "[OK]    ${stage}/${tag} acc=$(read_metric "${csv}" Accuracy) ece=$(read_metric "${csv}" ECE.)"
  else
    printf '%s\tFAIL\t%s\t%s\t\t\t\t%s\n' "${stage}" "${tag}" "$(basename "${entry}")" "${csv}" >> "${MANIFEST}"
    echo "[FAIL]  ${stage}/${tag} (see ${stdout})"
  fi
}

# ---------------------------------------------------------------- Stage 1: fixed direction queue
# Geometry family (atpt entry, run_type=tpt_otpt, O-TPT lambda_term=18 kept as shared base)
run_job smoke d00_otpt_baseline  "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18
run_job smoke d01_atpt_hard_l0p5 "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_atpt --lam_atpt 0.5
run_job smoke d02_atpt_hard_l1   "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_atpt --lam_atpt 1
run_job smoke d03_atpt_hard_l2   "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_atpt --lam_atpt 2
run_job smoke d04_atpt_hard_l5   "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_atpt --lam_atpt 5
run_job smoke d05_atpt_soft_l1   "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_atpt --lam_atpt 1 --atpt_softmin_temp 0.1
run_job smoke d06_atpt_soft_l2   "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_atpt --lam_atpt 2 --atpt_softmin_temp 0.1
run_job smoke d07_soc_l1         "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_soc --lam_soc 1
run_job smoke d08_soc_l5         "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_soc --lam_soc 5
run_job smoke d09_soc_l18        "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_soc --lam_soc 18
run_job smoke d10_trust_ctx      "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_trust_region --lam_trust_region 0.01 --trust_region_mode ctx
run_job smoke d11_trust_both     "${ATPT_ENTRY}" --run_type tpt_otpt --lambda_term 18 --use_trust_region --lam_trust_region 0.01 --trust_region_mode both

# nc_sem family (dedicated entry, run_type=tpt_nc_sem)
run_job smoke d12_nc_sem         "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --lam_nc_sem 1 --sem_alpha 0.5
run_job smoke d13_sem_ortho      "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --lam_nc_sem 1 --sem_alpha 0.0
run_job smoke d14_mm_ortho       "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --use_mm_ortho --lam_nc_sem 1 --sem_alpha 0.5 --lam_mm_visual 0.2 --lam_mm_cross 0.2
run_job smoke d15_cache_ortho    "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --use_cache_ortho --lam_nc_sem 1 --sem_alpha 0.5 --lam_cache 0.5
run_job smoke d16_dist_align     "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --use_dist_align --lam_nc_sem 1 --sem_alpha 0.5
run_job smoke d17_proda_ortho    "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --use_proda_ortho --lam_nc_sem 1 --sem_alpha 0.5
run_job smoke d18_adv_ortho      "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_nc_sem --use_adv_ortho --lam_nc_sem 1 --sem_alpha 0.5
run_job smoke d19_entropy_target "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_entropy_target --lam_entropy_target 2.0 --entropy_target_mode floor
run_job smoke d20_logitnorm      "${NCSEM_ENTRY}" --run_type tpt_nc_sem --use_logitnorm_tpt --lam_logitnorm 0.003 --logitnorm_tau 0.04

# ---------------------------------------------------------------- Gate: rank by ECE, pick baseline + top N
"${PYTHON_BIN}" - "${MANIFEST}" "${RUN_ROOT}" "${TOP_N}" <<'PY'
import csv, sys
manifest, run_root, top_n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
with open(manifest) as fp:
    for r in csv.DictReader(fp, delimiter="\t"):
        if r["stage"] == "smoke" and r["status"] == "OK" and r["ece"]:
            rows.append(r)
rows.sort(key=lambda r: float(r["ece"]))
baseline = next((r for r in rows if r["tag"] == "d00_otpt_baseline"), None)
picked, seen = [], set()
if baseline:
    picked.append(baseline); seen.add(baseline["tag"])
for r in rows:
    if r["tag"] not in seen:
        picked.append(r); seen.add(r["tag"])
    if len(picked) >= top_n + 1:
        break
with open(f"{run_root}/stage2_jobs.tsv", "w") as fp:
    fp.write("tag\tentry\n")
    for r in picked:
        fp.write(f"{r['tag']}\t{r['entry']}\n")
print("=== smoke ranking (by ECE) ===")
for r in rows:
    mark = ">>" if r["tag"] in seen else "  "
    print(f"{mark} {r['tag']:<22} acc={r['acc']:<7} ece={r['ece']}")
PY

# ---------------------------------------------------------------- Stage 2: full runs for selected configs
declare -A ENTRY_OF=(
  [atpt]="${ATPT_ENTRY}" [ncsem]="${NCSEM_ENTRY}"
)
# Reconstruct full extra args by replaying the same queue through a tag->args lookup file
"${PYTHON_BIN}" - "${ROOT_DIR}" "${RUN_ROOT}" <<'PY'
import os, sys
root, run_root = sys.argv[1], sys.argv[2]
# tag -> (entry_key, extra args), kept in sync with the Stage-1 queue above
jobs = {
 "d00_otpt_baseline":  ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18"]),
 "d01_atpt_hard_l0p5": ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_atpt","--lam_atpt","0.5"]),
 "d02_atpt_hard_l1":   ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_atpt","--lam_atpt","1"]),
 "d03_atpt_hard_l2":   ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_atpt","--lam_atpt","2"]),
 "d04_atpt_hard_l5":   ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_atpt","--lam_atpt","5"]),
 "d05_atpt_soft_l1":   ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_atpt","--lam_atpt","1","--atpt_softmin_temp","0.1"]),
 "d06_atpt_soft_l2":   ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_atpt","--lam_atpt","2","--atpt_softmin_temp","0.1"]),
 "d07_soc_l1":         ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_soc","--lam_soc","1"]),
 "d08_soc_l5":         ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_soc","--lam_soc","5"]),
 "d09_soc_l18":        ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_soc","--lam_soc","18"]),
 "d10_trust_ctx":      ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_trust_region","--lam_trust_region","0.01","--trust_region_mode","ctx"]),
 "d11_trust_both":     ("atpt",  ["--run_type","tpt_otpt","--lambda_term","18","--use_trust_region","--lam_trust_region","0.01","--trust_region_mode","both"]),
 "d12_nc_sem":         ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--lam_nc_sem","1","--sem_alpha","0.5"]),
 "d13_sem_ortho":      ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--lam_nc_sem","1","--sem_alpha","0.0"]),
 "d14_mm_ortho":       ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--use_mm_ortho","--lam_nc_sem","1","--sem_alpha","0.5","--lam_mm_visual","0.2","--lam_mm_cross","0.2"]),
 "d15_cache_ortho":    ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--use_cache_ortho","--lam_nc_sem","1","--sem_alpha","0.5","--lam_cache","0.5"]),
 "d16_dist_align":     ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--use_dist_align","--lam_nc_sem","1","--sem_alpha","0.5"]),
 "d17_proda_ortho":    ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--use_proda_ortho","--lam_nc_sem","1","--sem_alpha","0.5"]),
 "d18_adv_ortho":      ("ncsem", ["--run_type","tpt_nc_sem","--use_nc_sem","--use_adv_ortho","--lam_nc_sem","1","--sem_alpha","0.5"]),
 "d19_entropy_target": ("ncsem", ["--run_type","tpt_nc_sem","--use_entropy_target","--lam_entropy_target","2.0","--entropy_target_mode","floor"]),
 "d20_logitnorm":      ("ncsem", ["--run_type","tpt_nc_sem","--use_logitnorm_tpt","--lam_logitnorm","0.003","--logitnorm_tau","0.04"]),
}
selected = []
with open(f"{run_root}/stage2_jobs.tsv") as fp:
    next(fp)
    for line in fp:
        selected.append(line.strip().split("\t")[0])
with open(f"{run_root}/stage2_commands.tsv", "w") as fp:
    fp.write("tag\tentry_key\textra\n")
    for tag in selected:
        entry_key, extra = jobs[tag]
        fp.write(f"{tag}\t{entry_key}\t{' '.join(extra)}\n")
PY

while IFS=$'\t' read -r tag entry_key extra; do
  [ "${tag}" = "tag" ] && continue
  entry="${ENTRY_OF[${entry_key}]}"
  # shellcheck disable=SC2086
  run_job full "${tag}" "${entry}" ${extra}
done < "${RUN_ROOT}/stage2_commands.tsv"

# ---------------------------------------------------------------- Final summaries
"${PYTHON_BIN}" - "${MANIFEST}" "${RUN_ROOT}" <<'PY'
import csv, sys
manifest, run_root = sys.argv[1], sys.argv[2]
for stage, out in [("smoke", f"{run_root}/smoke_summary.csv"), ("full", f"{run_root}/full_summary.csv")]:
    rows = [r for r in csv.DictReader(open(manifest), delimiter="\t") if r["stage"] == stage]
    def keyf(r):
        return float(r["ece"]) if r["status"] == "OK" and r["ece"] else float("inf")
    rows.sort(key=keyf)
    with open(out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["stage","status","tag","entry","acc","top5","ece","csv"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(f"--- {stage} summary -> {out}")
    for r in rows:
        print(f"[{r['status']}] {r['tag']:<22} acc={r['acc'] or '-':<7} top5={r['top5'] or '-':<7} ece={r['ece'] or '-'}")
PY

echo "ALL_DONE ${RUN_ROOT}" > "${RUN_ROOT}/DONE.marker"
echo "[LOOP] finished at $(date +%Y-%m-%d_%H:%M:%S), RUN_ROOT=${RUN_ROOT}"
