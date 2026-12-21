"""Generate the optimizer-controls supplement from completed runs only."""
import csv
import glob
from pathlib import Path
import numpy as np
from summarize_all import collect
from zaec_posthoc_sim import load, metrics

ROOT = Path(__file__).resolve().parents[1]
print("# ARC-TPT 优化器对照：完整结果\n")
print("Acc、ECE 和 Top-5 来自运行 CSV；± 为同种子重复的总体标准差。NLL、Brier 来自独立导出的同种子单次完整后验，不能解释成三次重复的均值。花卉另一次专门导出的 CSV 不并入重复。空白表示没有逐样本产物。\n")
for ds, size in [('Flower102', 2463), ('DTD', 1692), ('Pets', 3669)]:
    for seed in (0, 1, 2):
        roots = sorted((ROOT/'log').glob(f"arc_v3_{'full' if ds=='Flower102' else 'multi'}_{ds}_seed{seed}_gpu*"))
        rec = collect([str(p) for p in roots])
        if not rec:
            continue
        print(f"\n## {ds}，seed {seed}\n")
        print("|配置|次数|Acc|ECE|Top-5|NLL|Brier|\n|---|---:|---:|---:|---:|---:|---:|")
        for tag, rows in sorted(rec.items()):
            stats = []
            for k in ('Accuracy','ECE.','Top-5 acc.'):
                vals = [r[k] for r in rows]
                stats.append(f"{np.mean(vals):.2f} ± {np.std(vals):.2f}")
            nb = ['—','—']
            for path in (ROOT/'log').glob(f"arc_v3_multi_{ds}_seed{seed}_gpu*/post/{tag}_rep1.jsonl"):
                p, y = load(path)
                assert len(y) == size
                nb = [f"{x:.3f}" for x in metrics(p, y)[2:]]
            print('|'+ '|'.join([tag,str(len(rows)),*stats,*nb])+'|')
