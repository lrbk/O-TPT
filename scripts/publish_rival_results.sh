#!/usr/bin/env bash
# One-off publisher for an explicitly authorized experiment. Run on the
# devbox, where the existing Git checkout has access to its configured origin.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
repo=${1:?pass the publication checkout}
out="$src/log/rival_loop"
for ((i=0;i<960;i++)); do
  [[ ! -s "$out/results.md" ]] || break
  if [[ -f "$out/run.lock" ]] && flock -n "$out/run.lock" true; then
    echo 'GPU queue exited before producing a complete report' >&2
    exit 1
  fi
  sleep 60
done
test -s "$out/results.md"
tmp=$(mktemp -d)
git -C "$repo" fetch origin main
git -C "$repo" worktree add --detach "$tmp" origin/main
trap 'git -C "$repo" worktree remove "$tmp"' EXIT
dest="$tmp/log/rival_loop"
mkdir -p "$dest"
cp "$out"/decision.json "$out"/results.md "$out"/*_otpt.json "$out"/*_atpt.json "$dest/"
for f in "$out"/*_otpt.csv "$out"/*_atpt.csv; do cp "$f" "$dest/"; done
summary=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("没有组合通过预设门槛，保留 O-TPT 基线。" if d["base"]=="stop" else "seed 0 筛选通过 %s / %s；换种子复测见表，不能视作独立测试集。" % (d["base"],d["rule"]))' "$out/decision.json")
printf '\n## 近邻读出实验结果\n\n%s [完整结果与翻转统计](../log/rival_loop/results.md)。\n' "$summary" >> "$tmp/paper/ARC-TPT_draft_zh-CN.md"
git -C "$tmp" add log/rival_loop paper/ARC-TPT_draft_zh-CN.md
git -C "$tmp" commit -m "Report paired three-dataset view and angular-rival experiments"
git -C "$tmp" push origin HEAD:main
