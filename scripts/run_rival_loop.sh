#!/usr/bin/env bash
# Run on the worker: one card, resumable; never treat partial caches as results.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-../miniconda3/envs/otpt/bin/python}
out=log/rival_loop
mkdir -p "$out"
exec 9>"$out/run.lock"; flock -n 9 || exit 0
run_cell() {
  local ds=$1 seed=$2 method=$3 n=$4
  local key="${ds}_${seed}_${method}" coef=80
  local opt=()
  [[ $ds != Pets ]] || coef=-30
  [[ $method != atpt ]] || opt=(--use_atpt --atpt_impl paper --lam_atpt "$coef" --atpt_tau 0.99999)
  if [[ $n != full ]]; then key="${key}_n${n}"; opt+=(--max_test_samples "$n"); fi
  [[ ! -s "$out/$key.json" ]] || return 0
  : > "$out/$key.jsonl.part"
  "$py" -u otpt_classification_atpt.py "${DATA_ROOT:-dataset}" --test_sets "$ds" --seed "$seed" \
    -a ViT-B/16 -b 64 --gpu "${GPU_ID:-0}" --tpt --ctx_init a_photo_of_a --run_type tpt_otpt \
    --lambda_term 18 "${opt[@]}" --rival_cache "$out/$key.jsonl.part" --csv_log "$out/$key.csv" > "$out/$key.stdout" 2>&1
  "$py" scripts/rival_loop.py score "$out/$key.jsonl.part" "$ds" "$n" > "$out/$key.json.tmp"
  mv "$out/$key.json.tmp" "$out/$key.json"
}
for ds in Flower102 DTD Pets; do run_cell "$ds" 0 otpt 64; done
for method in otpt atpt; do
  for ds in Flower102 DTD Pets; do run_cell "$ds" 0 "$method" full; done
done
"$py" scripts/rival_loop.py decide "$out" > "$out/decision.json.tmp"
mv "$out/decision.json.tmp" "$out/decision.json"
base=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["base"])' "$out/decision.json")
if [[ $base != stop ]]; then
  for seed in 1 2; do
    for ds in Flower102 DTD Pets; do
      run_cell "$ds" "$seed" otpt full
      if [[ $base != otpt ]]; then run_cell "$ds" "$seed" "$base" full; fi
    done
  done
fi
"$py" scripts/rival_loop.py report "$out" > "$out/results.md.tmp"
mv "$out/results.md.tmp" "$out/results.md"
