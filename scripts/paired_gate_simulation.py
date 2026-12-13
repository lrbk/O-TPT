#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""zero-shot vs adapted 配对分析 + 选择性适应门控 headroom 模拟（v3 立项证据）。

两份 JSONL 均由 ARC_CAL_DEBUG 产出、同 seed 同加载器（顺序一致由 label 序列实证）。
字段含 conf/correct/entropy/margin/.../label/pred。

分析：
  1) 顺序校验（label 逐样本相同）；
  2) 预测翻转分解 W→C / C→W 与置信度漂移 Δconf；
  3) H1 预测级门控：zero-shot conf<=tau 的样本回退 zero-shot 预测（等价在线跳过适应）；
  4) H2 置信度替换：保留 adapted argmax（Acc 不变），不确定样本用 zero-shot conf；
  5) H3 oracle 门控上界：仅当 adapted 错误时回退 zero-shot；
  6) 门控信号质量：zero-shot conf 对“适应是否有益”的 AUC。

用法：python scripts/paired_gate_simulation.py [zs.jsonl] [ad.jsonl]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
ZS_PATH = ROOT / "log" / "cal_pair" / "zeroshot.jsonl"
AD_PATH = ROOT / "log" / "cal_pair" / "adapted.jsonl"
NUM_BINS = 20


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def ece20(conf, correct):
    correct = correct.astype(np.int64)
    boundaries = np.linspace(0, 1, NUM_BINS + 1)
    cnt = np.zeros(NUM_BINS, dtype=np.int64)
    cc = np.zeros(NUM_BINS, dtype=np.int64)
    csum = np.zeros(NUM_BINS)
    for c, y in zip(conf, correct):
        b = min(max(np.searchsorted(boundaries, c, side="left") - 1, 0), NUM_BINS - 1)
        cnt[b] += 1
        cc[b] += y
        csum[b] += c
    acc = np.where(cnt > 0, cc / np.maximum(cnt, 1), 0.0)
    cf = np.where(cnt > 0, csum / np.maximum(cnt, 1), 0.0)
    return float((np.abs(acc - cf) * cnt / len(conf)).sum() * 100)


def main():
    zs_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ZS_PATH
    ad_path = Path(sys.argv[2]) if len(sys.argv) > 2 else AD_PATH
    zs, ad = load(zs_path), load(ad_path)
    assert len(zs["label"]) == len(ad["label"]), "样本数不一致"
    n = len(zs["label"])

    print("=" * 100)
    print(f"配对：{zs_path.name} vs {ad_path.name}  N={n}")
    print("=" * 100)
    order_match = float((zs["label"] == ad["label"]).mean())
    print(f"【1】label 序列一致率={order_match:.4f}（须为 1.0000 才能逐样本配对）")
    if order_match < 1.0:
        print("顺序不一致，终止配对分析")
        return

    zs_c = zs["correct"].astype(int)
    ad_c = ad["correct"].astype(int)
    print(f"\n【2】预测翻转分解（Acc: zs={100 * zs_c.mean():.2f} -> ad={100 * ad_c.mean():.2f}）")
    w2c = int(((zs_c == 0) & (ad_c == 1)).sum())
    c2w = int(((zs_c == 1) & (ad_c == 0)).sum())
    both_c = int(((zs_c == 1) & (ad_c == 1)).sum())
    both_w = int(((zs_c == 0) & (ad_c == 0)).sum())
    print(f"  W→C（适应救回）={w2c}  C→W（适应弄坏）={c2w}  净收益={w2c - c2w}  两者都对={both_c}  两者都错={both_w}")

    dconf = ad["conf"] - zs["conf"]
    print(f"\n  Δconf(ad-zs) 总体 mean={dconf.mean():.4f} median={np.median(dconf):.4f}")
    for name, mask in [("W→C", (zs_c == 0) & (ad_c == 1)), ("C→W", (zs_c == 1) & (ad_c == 0)),
                       ("都对", (zs_c == 1) & (ad_c == 1)), ("都错", (zs_c == 0) & (ad_c == 0))]:
        if mask.sum() == 0:
            continue
        print(f"  {name:<6} n={mask.sum():<5} Δconf mean={dconf[mask].mean():.4f}  zs conf={zs['conf'][mask].mean():.4f} -> ad conf={ad['conf'][mask].mean():.4f}")

    print("\n  按 zero-shot 置信桶看适应的置信漂移（正=锐化）")
    print(f"  {'zs conf 桶':<16}{'n':>7}{'Δconf mean':>13}{'ad 错误率':>12}{'zs 错误率':>12}")
    for lo, hi in [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]:
        m = (zs["conf"] > lo) & (zs["conf"] <= hi)
        if m.sum() == 0:
            continue
        print(f"  ({lo:.2f},{hi:.2f}]{'':<6}{m.sum():>7}{dconf[m].mean():>13.4f}{100 * (1 - ad_c[m].mean()):>12.2f}{100 * (1 - zs_c[m].mean()):>12.2f}")

    # 门控信号质量：适应净有益 = ad_c - zs_c（+1/0/-1），二分类化“适应是否带来正确翻转”
    benefit = ((zs_c == 0) & (ad_c == 1)).astype(int)
    harm = ((zs_c == 1) & (ad_c == 0)).astype(int)
    print("\n【3】门控信号质量（zero-shot conf 对适应收益/伤害的判别力，AUC≈0.5=无信息）")
    print(f"  zs-conf AUC 预测 W→C 收益: {roc_auc_score(benefit, -zs['conf']):.4f}（低 conf 是否更可能被救回）")
    print(f"  zs-conf AUC 预测 C→W 伤害: {roc_auc_score(harm, zs['conf']):.4f}（高 conf 是否更可能被弄坏）")
    print(f"  zs-margin AUC 预测 C→W 伤害: {roc_auc_score(harm, zs['margin']):.4f}")

    print("\n【4】H1 预测级门控（zs conf<=tau 回退 zero-shot；tau=0 等价纯 adapted，tau=1 等价纯 zero-shot）")
    print(f"  {'tau':>6}{'回退样本%':>11}{'Hybrid Acc':>12}{'Hybrid ECE':>12}{'vs ad ECE':>11}")
    for tau in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:
        gate = zs["conf"] <= tau
        h_conf = np.where(gate, zs["conf"], ad["conf"])
        h_correct = np.where(gate, zs_c, ad_c)
        print(f"  {tau:>6.2f}{100 * gate.mean():>11.2f}{100 * h_correct.mean():>12.2f}{ece20(h_conf, h_correct):>12.4f}{ece20(h_conf, h_correct) - ece20(ad['conf'], ad_c):>11.4f}")

    print("\n【5】H2 置信度替换（保留 adapted argmax，Acc 恒为 adapted 水平；不确定样本 conf 换 zs 值）")
    print(f"  {'tau':>6}{'替换样本%':>11}{'Acc':>10}{'ECE':>10}{'vs ad ECE':>11}")
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        gate = zs["conf"] <= tau
        h_conf = np.where(gate, zs["conf"], ad["conf"])
        print(f"  {tau:>6.2f}{100 * gate.mean():>11.2f}{100 * ad_c.mean():>10.2f}{ece20(h_conf, ad_c):>10.4f}{ece20(h_conf, ad_c) - ece20(ad['conf'], ad_c):>11.4f}")

    print("\n【6】H3 oracle 门控上界（仅 adapted 错误时回退 zero-shot；展示门控路线的理论天花板）")
    gate = ad_c == 0
    h_conf = np.where(gate, zs["conf"], ad["conf"])
    h_correct = np.where(gate, zs_c, ad_c)
    print(f"  回退样本={gate.sum()} ({100 * gate.mean():.2f}%)  Hybrid Acc={100 * h_correct.mean():.2f}  Hybrid ECE={ece20(h_conf, h_correct):.4f}")
    print(f"  参照：纯 adapted Acc={100 * ad_c.mean():.2f} ECE={ece20(ad['conf'], ad_c):.4f}；纯 zero-shot Acc={100 * zs_c.mean():.2f} ECE={ece20(zs['conf'], zs_c):.4f}")


if __name__ == "__main__":
    main()
