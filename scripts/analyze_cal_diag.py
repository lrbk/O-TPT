#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐样本校准诊断分析（ARC-TPT 决策依据，只读）。

输入：ARC_CAL_DEBUG 产出的 JSONL，每行字段
  conf, correct, entropy, margin, delta_max, collision_mse, frac_pos, g_max
口径：与 otpt_classification_atpt.py 的 ECE_Loss(num_bins=20) 完全一致
  （linspace(0,1,21) 边界，lower < conf <= upper，ECE 乘 100 报告）。

输出：
  1) 复算 Acc/ECE，与同批 CSV 对齐校验；
  2) 按 correct 分组的不确定性 / 几何统计；
  3) 几何量跨样本恒定性（CV、分位数）——判定自适应 lambda 前提；
  4) 不确定性↔几何 Pearson/Spearman、各标量对 correct 的 AUC；
  5) 20-bin 可靠性表与 ECE 贡献分解（高置信错误 vs 低置信正确）；
  6) correct × 置信度四象限 + 高置信错误样本的几何画像。

用法：
  python scripts/analyze_cal_diag.py [path.jsonl]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

DEFAULT_JSONL = Path(__file__).resolve().parent.parent / "log" / "cal_diag" / "otpt_baseline_full.jsonl"
NUM_BINS = 20
GEOM_KEYS = ["delta_max", "collision_mse", "frac_pos", "g_max"]
UNC_KEYS = ["conf", "entropy", "margin"]


def load_records(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    data = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in rows[0].keys() if k != "correct"}
    data["correct"] = np.array([1 if r["correct"] else 0 for r in rows], dtype=np.int64)
    return data


def replicate_ece(conf, correct, num_bins=NUM_BINS):
    """逐行复刻 ECE_Loss：lower < conf <= upper，空 bin 计 0 贡献。"""
    boundaries = np.linspace(0, 1, num_bins + 1)
    bin_count = np.zeros(num_bins, dtype=np.int64)
    bin_correct = np.zeros(num_bins, dtype=np.int64)
    bin_conf_sum = np.zeros(num_bins, dtype=np.float64)
    assigned = 0
    for c, y in zip(conf, correct):
        idx = -1
        for b in range(num_bins):
            if boundaries[b] < c <= boundaries[b + 1]:
                idx = b
                break
        if idx < 0:
            continue
        assigned += 1
        bin_count[idx] += 1
        bin_correct[idx] += y
        bin_conf_sum[idx] += c
    bin_acc = np.where(bin_count > 0, bin_correct / np.maximum(bin_count, 1), 0.0)
    bin_conf = np.where(bin_count > 0, bin_conf_sum / np.maximum(bin_count, 1), 0.0)
    n = len(conf)
    contrib = np.where(bin_count > 0, np.abs(bin_acc - bin_conf) * bin_count / n, 0.0)
    return {
        "ece": contrib.sum() * 100,
        "assigned": assigned,
        "boundaries": boundaries,
        "bin_count": bin_count,
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "contrib": contrib * 100,
    }


def fmt(x, digits=4):
    if isinstance(x, (float, np.floating)):
        return f"{x:.{digits}f}"
    return str(x)


def group_table(data):
    print("\n" + "=" * 92)
    print("【2】按 correct 分组：不确定性 vs 几何量（mean ± std，附中位数）")
    print("=" * 92)
    keys = UNC_KEYS + GEOM_KEYS
    header = f"{'field':<14}{'wrong(n=%d) mean' % (1 - data['correct']).sum():>20}{'median':>10}{'correct(n=%d) mean' % data['correct'].sum():>22}{'median':>10}{'Cohen-d':>10}"
    print(header)
    for k in keys:
        x0 = data[k][data["correct"] == 0]
        x1 = data[k][data["correct"] == 1]
        pooled_std = math.sqrt((x0.var(ddof=1) + x1.var(ddof=1)) / 2.0) if len(x0) > 1 and len(x1) > 1 else float("nan")
        d = (x1.mean() - x0.mean()) / pooled_std if pooled_std > 0 else float("nan")
        print(f"{k:<14}{x0.mean():>20.5f}{np.median(x0):>10.5f}{x1.mean():>22.5f}{np.median(x1):>10.5f}{d:>10.3f}")


def geometry_constancy(data):
    print("\n" + "=" * 92)
    print("【3】几何量跨样本恒定性（CV=std/mean 越小越接近常量；自适应 lambda 需要样本间变异）")
    print("=" * 92)
    print(f"{'field':<14}{'mean':>12}{'std':>12}{'CV':>10}{'p05':>10}{'p25':>10}{'p50':>10}{'p75':>10}{'p95':>10}{'min':>10}{'max':>10}")
    for k in GEOM_KEYS:
        x = data[k]
        cv = x.std(ddof=1) / abs(x.mean()) if abs(x.mean()) > 1e-12 else float("nan")
        qs = np.percentile(x, [5, 25, 50, 75, 95])
        print(f"{k:<14}{x.mean():>12.6f}{x.std(ddof=1):>12.6f}{cv:>10.4f}" + "".join(f"{q:>10.5f}" for q in qs) + f"{x.min():>10.5f}{x.max():>10.5f}")


def correlation_block(data):
    print("\n" + "=" * 92)
    print("【4a】相关性：行=几何量，列=不确定性指标（Pearson / Spearman）")
    print("=" * 92)
    print(f"{'geometry':<14}" + "".join(f"{u+' P':>14}{u+' rho':>14}" for u in UNC_KEYS))
    for g in GEOM_KEYS:
        cells = []
        for u in UNC_KEYS:
            p = stats.pearsonr(data[g], data[u])[0]
            s = stats.spearmanr(data[g], data[u])[0]
            cells.append(f"{p:>14.4f}{s:>14.4f}")
        print(f"{g:<14}" + "".join(cells))

    print("\n【4b】各标量对 correct 的判别力（Pearson 点二列相关 + AUC，AUC≈0.5 = 无信息）")
    print(f"{'scalar':<14}{'point-biserial':>16}{'AUC(correct)':>16}")
    for k in UNC_KEYS + GEOM_KEYS:
        pb = stats.pearsonr(data[k], data["correct"])[0]
        auc = roc_auc_score(data["correct"], data[k])
        auc = max(auc, 1 - auc)  # 方向无关的判别力
        print(f"{k:<14}{pb:>16.4f}{auc:>16.4f}")

    print("\n【4c】仅错误样本内：几何量与置信度的相关（能否识别“高置信错误”）")
    wrong = data["correct"] == 0
    print(f"{'geometry':<14}{'vs conf P':>14}{'vs conf rho':>14}{'vs entropy P':>16}{'vs entropy rho':>16}")
    for g in GEOM_KEYS:
        p_c = stats.pearsonr(data[g][wrong], data["conf"][wrong])[0]
        s_c = stats.spearmanr(data[g][wrong], data["conf"][wrong])[0]
        p_e = stats.pearsonr(data[g][wrong], data["entropy"][wrong])[0]
        s_e = stats.spearmanr(data[g][wrong], data["entropy"][wrong])[0]
        print(f"{g:<14}{p_c:>14.4f}{s_c:>14.4f}{p_e:>16.4f}{s_e:>16.4f}")


def reliability_table(ece):
    print("\n" + "=" * 92)
    print("【5】20-bin 可靠性表（ECE 贡献按占比降序解读；gap=conf-acc>0 表示过自信）")
    print("=" * 92)
    print(f"{'bin':>4}{'range':>13}{'count':>8}{'frac%':>8}{'conf':>9}{'acc':>9}{'gap':>9}{'ECE贡献':>10}")
    n = ece["bin_count"].sum()
    order = np.argsort(-ece["contrib"])
    for b in order:
        if ece["bin_count"][b] == 0:
            continue
        lo, hi = ece["boundaries"][b], ece["boundaries"][b + 1]
        gap = ece["bin_conf"][b] - ece["bin_acc"][b]
        print(f"{b:>4}{f'[{lo:.2f},{hi:.2f}]':>13}{ece['bin_count'][b]:>8}{100 * ece['bin_count'][b] / n:>8.2f}"
              f"{ece['bin_conf'][b]:>9.4f}{ece['bin_acc'][b]:>9.4f}{gap:>9.4f}{ece['contrib'][b]:>10.4f}")
    over = sum(ece["contrib"][b] for b in range(NUM_BINS) if ece["bin_count"][b] > 0 and ece["bin_conf"][b] > ece["bin_acc"][b])
    under = sum(ece["contrib"][b] for b in range(NUM_BINS) if ece["bin_count"][b] > 0 and ece["bin_conf"][b] < ece["bin_acc"][b])
    print(f"\n过自信(conf>acc)总贡献={over:.4f}  欠自信(conf<acc)总贡献={under:.4f}  合计={ece['ece']:.4f}")


def quadrant_analysis(data):
    print("\n" + "=" * 92)
    print("【6】correct × 置信度象限（阈值 0.5 / 0.9）及高置信错误的几何画像")
    print("=" * 92)
    n = len(data["correct"])
    bins_def = [("conf<=0.5", data["conf"] <= 0.5), ("0.5<conf<=0.9", (data["conf"] > 0.5) & (data["conf"] <= 0.9)), ("conf>0.9", data["conf"] > 0.9)]
    for name, mask in bins_def:
        sub_c = data["correct"][mask]
        print(f"\n{name}: n={mask.sum()} ({100 * mask.sum() / n:.2f}%)  错误率={100 * (1 - sub_c.mean()):.2f}%  平均conf={data['conf'][mask].mean():.4f}")
    wrong = data["correct"] == 0
    hc_wrong = wrong & (data["conf"] > 0.9)
    lc_correct = (data["correct"] == 1) & (data["conf"] <= 0.5)
    print(f"\n高置信错误(conf>0.9 & wrong): {hc_wrong.sum()} 条，占全部错误 {100 * hc_wrong.sum() / max(wrong.sum(), 1):.2f}%，占全样本 {100 * hc_wrong.sum() / n:.2f}%")
    print(f"低置信正确(conf<=0.5 & correct): {lc_correct.sum()} 条，占全样本 {100 * lc_correct.sum() / n:.2f}%")
    print(f"\n{'group':<28}" + "".join(f"{k:>14}" for k in GEOM_KEYS))
    for label, mask in [
        ("high-conf wrong", hc_wrong),
        ("all wrong", wrong),
        ("all correct", data["correct"] == 1),
        ("low-conf correct", lc_correct),
    ]:
        if mask.sum() == 0:
            print(f"{label:<28}" + "".join(f"{'-':>14}" for _ in GEOM_KEYS))
            continue
        print(f"{label + ' (n=%d)' % mask.sum():<28}" + "".join(f"{data[k][mask].mean():>14.6f}" for k in GEOM_KEYS))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSONL
    data = load_records(path)
    n = len(data["correct"])
    print("=" * 92)
    print(f"【1】数据校验：{path}  N={n}")
    print("=" * 92)
    acc = 100 * data["correct"].mean()
    ece = replicate_ece(data["conf"], data["correct"])
    print(f"复算 Acc={acc:.2f}  复算 ECE(20bin)={ece['ece']:.2f}  入桶样本={ece['assigned']}/{n}")
    print("（对照同批 CSV：Accuracy 69.27 / ECE. 3.60；Top-1 69.35 为 batch 口径差异）")
    group_table(data)
    geometry_constancy(data)
    correlation_block(data)
    reliability_table(ece)
    quadrant_analysis(data)
    print("\n" + "=" * 92)
    print("分析完成。")


if __name__ == "__main__":
    main()
