#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""置信度软化 headroom 模拟（v3 立项前的收益上限验证，无需 GPU）。

证据前提（analyze_cal_diag.py 已证实）：
  * 91.5% 的 ECE 来自中低置信桶的过自信，高置信桶(>0.95)几乎完美；
  * 几何量对 correct 的 AUC≈0.51，无判别力；不确定性量 AUC≈0.87。
本脚本在“只改 conf、不改 argmax”（Acc 严格不变）的约束下，模拟三类
label-free 后验软化机制能把 ECE 压到多少：
  (A) 全局温度近似 T（均匀次大概率假设，K 类闭式映射，保持 argmax）；
  (B) 仿射收缩 conf' = c + (conf-c)/T，向中心 c 回缩；
  (C) 选择性软化：仅对 conf<=tau 的不确定样本施加温度 T，高置信样本不动。
ECE 口径与 ECE_Loss(20) 完全一致。

用法：python scripts/simulate_tempering.py [path.jsonl]
"""
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT_JSONL = Path(__file__).resolve().parent.parent / "log" / "cal_diag" / "otpt_baseline_full.jsonl"
NUM_BINS = 20
NUM_CLASSES = 102


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    conf = np.array([r["conf"] for r in rows])
    correct = np.array([1 if r["correct"] else 0 for r in rows], dtype=np.int64)
    return conf, correct


def ece20(conf, correct):
    boundaries = np.linspace(0, 1, NUM_BINS + 1)
    cnt = np.zeros(NUM_BINS, dtype=np.int64)
    cc = np.zeros(NUM_BINS, dtype=np.int64)
    csum = np.zeros(NUM_BINS)
    for c, y in zip(conf, correct):
        b = np.searchsorted(boundaries, c, side="left") - 1
        b = min(max(b, 0), NUM_BINS - 1)
        cnt[b] += 1
        cc[b] += y
        csum[b] += c
    acc = np.where(cnt > 0, cc / np.maximum(cnt, 1), 0.0)
    cf = np.where(cnt > 0, csum / np.maximum(cnt, 1), 0.0)
    return float((np.abs(acc - cf) * cnt / len(conf)).sum() * 100)


def temp_map(conf, T, K=NUM_CLASSES):
    """均匀次大假设下的温度软化闭式解，单调且保持 argmax。"""
    p = np.clip(conf, 1e-6, 1 - 1e-6)
    r = p * (K - 1) / (1 - p)          # 最大/次大 logit 比
    r_t = r ** (1.0 / T)
    return r_t / (r_t + K - 1)


def affine_map(conf, T, center):
    return np.clip(center + (conf - center) / T, 1.0 / NUM_CLASSES, 1.0)


def selective(conf, T, tau, mapper):
    out = conf.copy()
    mask = conf <= tau
    out[mask] = mapper(conf[mask], T)
    return out, mask


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSONL
    conf, correct = load(path)
    base_ece = ece20(conf, correct)
    acc = 100 * correct.mean()
    print("=" * 96)
    print(f"输入 {path}  N={len(conf)}  Acc={acc:.2f}（所有映射保持 argmax，Acc 恒定）  原始 ECE={base_ece:.4f}")
    print("=" * 96)

    print("\n【A】全局温度近似（均匀次大假设；T<1 为反向锐化对照）")
    print(f"{'T':>6}{'ECE':>10}{'delta':>10}{'mean conf':>12}")
    best_a = (1, base_ece)
    for T in [0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]:
        cp = temp_map(conf, T)
        e = ece20(cp, correct)
        print(f"{T:>6.2f}{e:>10.4f}{e - base_ece:>10.4f}{cp.mean():>12.4f}")
        if e < best_a[1]:
            best_a = (T, e)

    print("\n【B】仿射收缩 conf'=c+(conf-c)/T")
    print(f"{'center':>8}{'T':>6}{'ECE':>10}{'delta':>10}")
    best_b = (float("nan"), 1, base_ece)
    for center in [1.0 / NUM_CLASSES, 0.2, 0.3, 0.5]:
        for T in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            cp = affine_map(conf, T, center)
            e = ece20(cp, correct)
            print(f"{center:>8.3f}{T:>6.2f}{e:>10.4f}{e - base_ece:>10.4f}")
            if e < best_b[2]:
                best_b = (center, T, e)

    print("\n【C】选择性温度软化（仅 conf<=tau 生效，直接对应 v3 不确定门控）")
    print(f"{'tau':>6}{'T':>6}{'ECE':>10}{'delta':>10}{'改动样本%':>12}")
    best_c = (float("nan"), 1, base_ece)
    for tau in [0.5, 0.7, 0.9, 1.0]:
        for T in [1.1, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]:
            cp, mask = selective(conf, T, tau, temp_map)
            e = ece20(cp, correct)
            print(f"{tau:>6.2f}{T:>6.2f}{e:>10.4f}{e - base_ece:>10.4f}{100 * mask.mean():>12.2f}")
            if e < best_c[2]:
                best_c = (tau, T, e)

    print("\n" + "=" * 96)
    print(f"最优 A：T={best_a[0]} ECE={best_a[1]:.4f}（降幅 {base_ece - best_a[1]:.4f}）")
    if best_b[2] < base_ece:
        print(f"最优 B：center={best_b[0]:.3f} T={best_b[1]} ECE={best_b[2]:.4f}（降幅 {base_ece - best_b[2]:.4f}）")
    else:
        print("最优 B：无任何仿射映射优于恒等映射（T=1），输出侧单调收缩无效")
    if best_c[2] < base_ece:
        print(f"最优 C：tau={best_c[0]} T={best_c[1]} ECE={best_c[2]:.4f}（降幅 {base_ece - best_c[2]:.4f}）")
    else:
        print("最优 C：选择性软化同样全部劣于恒等映射，不确定门控 + 事后改 conf 的路线被证伪")
    print("注：均为使用全样本 ECE 选参的 oracle 上界；label-free 机制实际收益取决于在线不确定信号质量。")


if __name__ == "__main__":
    main()
