#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ZAEC / SaLS 事后校准的忠实离线复现（无需 GPU），用于与 ARC-TPT v3 头对头。

输入两份带 'post' 字段的 JSONL（zero-shot / adapted，同序同 label，
由 ARC_CAL_DEBUG + ARC_POST_DEBUG=1 产出）。从后验取 log 恢复 logits
（softmax 平移不变，故 log(p) 与原始 logits 上的温度缩放严格等价）。

复现对象（arXiv 2608.05945, ZAEC）：
  - 仅对适应后熵低于零样本熵的样本（H(p_ad) < H(p_zs)，即被锐化的样本），
    二分搜索最小 T>=1 使 H(softmax(z_ad/T)) 恢复到 H(p_zs)；
  - 其余样本保持不变（单侧、保守）；
  - T>=1 不改变类排序，故 argmax 与 Acc 严格保持。
同时复现 SaLS：把 adapted logits 缩放到 zero-shot 的 logit range。

口径：ECE 20-bin（lower < conf <= upper）、NLL、Brier，与 posterior_anchor_sim.py 一致。

用法：
  python scripts/zaec_posthoc_sim.py [zs.jsonl] [ad.jsonl]
  （落盘：在 shell 侧 tee 到 log/zaec_headtohead/zaec_report.txt）
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ZS_PATH = ROOT / "log" / "cal_post" / "zeroshot.jsonl"
AD_PATH = ROOT / "log" / "cal_post" / "adapted.jsonl"
NUM_BINS = 20
EPS = 1e-12
BS_TOL = 1e-6
BS_ITERS = 60
T_MAX = 1e4


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    assert "post" in rows[0], f"{path} 缺少 post 字段（需 ARC_POST_DEBUG=1 重跑）"
    p = np.array([r["post"] for r in rows], dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    label = np.array([r["label"] for r in rows], dtype=np.int64)
    return p, label


def entropy(p):
    return -(p * np.log(np.clip(p, EPS, 1.0))).sum(axis=1)


def softmax_np(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def metrics(p, label):
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    correct = (pred == label).astype(np.int64)
    acc = 100 * correct.mean()
    boundaries = np.linspace(0, 1, NUM_BINS + 1)
    cnt = np.zeros(NUM_BINS, dtype=np.int64)
    cc = np.zeros(NUM_BINS, dtype=np.int64)
    csum = np.zeros(NUM_BINS)
    for c, y in zip(conf, correct):
        b = min(max(np.searchsorted(boundaries, c, side="left") - 1, 0), NUM_BINS - 1)
        cnt[b] += 1
        cc[b] += y
        csum[b] += c
    bacc = np.where(cnt > 0, cc / np.maximum(cnt, 1), 0.0)
    bconf = np.where(cnt > 0, csum / np.maximum(cnt, 1), 0.0)
    ece = float((np.abs(bacc - bconf) * cnt / len(label)).sum() * 100)
    nll = float(-np.log(np.clip(p[np.arange(len(label)), label], EPS, 1.0)).mean())
    onehot = np.zeros_like(p)
    onehot[np.arange(len(label)), label] = 1.0
    brier = float(((p - onehot) ** 2).sum(axis=1).mean())
    return acc, ece, nll, brier


def show(name, p, label, base=None):
    acc, ece, nll, brier = metrics(p, label)
    tail = "" if base is None else (
        f"  ΔECE={ece - base[1]:+.3f} ΔNLL={nll - base[2]:+.4f} ΔBrier={brier - base[3]:+.4f}"
    )
    print(f"{name:<30} Acc={acc:6.2f}  ECE={ece:5.3f}  NLL={nll:6.4f}  Brier={brier:6.4f}{tail}")
    return acc, ece, nll, brier


def sals(p_zs, p_ad):
    """SaLS：把 adapted logits 的 range 缩放到 zero-shot logits 的 range。"""
    z_zs = np.log(np.clip(p_zs, EPS, 1.0))
    z_ad = np.log(np.clip(p_ad, EPS, 1.0))
    r_zs = z_zs.max(axis=1) - z_zs.min(axis=1)
    r_ad = z_ad.max(axis=1) - z_ad.min(axis=1)
    scale = np.where(r_ad > EPS, r_zs / np.maximum(r_ad, EPS), 1.0)
    return softmax_np(z_ad * scale[:, None])


def zaec(p_zs, p_ad):
    """忠实复现 ZAEC：单侧零样本熵恢复，返回校准后验与诊断统计。"""
    h_zs = entropy(p_zs)
    h_ad = entropy(p_ad)
    z_ad = np.log(np.clip(p_ad, EPS, 1.0))
    n = p_ad.shape[0]

    temps = np.ones(n, dtype=np.float64)
    sharpened = h_ad < h_zs
    for i in np.where(sharpened)[0]:
        target = h_zs[i]
        zi = z_ad[i]
        # 熵随 T 单调增；先指数扩张上界
        lo, hi = 1.0, 1.0
        while entropy(softmax_np((zi / hi)[None, :]))[0] < target and hi < T_MAX:
            hi *= 2.0
        # 二分求最小 T 使 H(T) >= target
        for _ in range(BS_ITERS):
            mid = 0.5 * (lo + hi)
            h_mid = entropy(softmax_np((zi / mid)[None, :]))[0]
            if h_mid < target:
                lo = mid
            else:
                hi = mid
            if hi - lo < BS_TOL:
                break
        temps[i] = hi
    p_out = softmax_np(z_ad / temps[:, None])
    # 未被锐化的样本严格保持原后验
    p_out[~sharpened] = p_ad[~sharpened]
    return p_out, {
        "adjusted_frac": float(sharpened.mean()),
        "T_mean": float(temps[sharpened].mean()) if sharpened.any() else 1.0,
        "T_median": float(np.median(temps[sharpened])) if sharpened.any() else 1.0,
        "T_max": float(temps.max()),
        "argmax_flips": int((p_out.argmax(axis=1) != p_ad.argmax(axis=1)).sum()),
        "entropy_restore_mae": float(np.abs(entropy(p_out)[sharpened] - h_zs[sharpened]).mean())
        if sharpened.any() else 0.0,
    }


def main():
    zs_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ZS_PATH
    ad_path = Path(sys.argv[2]) if len(sys.argv) > 2 else AD_PATH
    p_zs, label = load(zs_path)
    p_ad, label2 = load(ad_path)
    assert len(label) == len(label2) and (label == label2).all(), "配对顺序不一致"
    n, K = p_ad.shape

    print("=" * 104)
    print(f"ZAEC / SaLS 事后校准头对头（忠实离线复现） N={n} K={K}")
    print("=" * 104)
    base = show("M0a O-TPT raw adapted", p_ad, label)
    show("M0b zero-shot", p_zs, label, base)
    show("O-TPT + SaLS", sals(p_zs, p_ad), label, base)
    p_zaec, diag = zaec(p_zs, p_ad)
    show("O-TPT + ZAEC", p_zaec, label, base)

    print("\n【ZAEC 诊断】")
    print(f"  被锐化样本占比（H_ad < H_zs）: {100 * diag['adjusted_frac']:.1f}%")
    print(f"  温度 T: mean={diag['T_mean']:.3f}  median={diag['T_median']:.3f}  max={diag['T_max']:.2f}")
    print(f"  argmax 翻转数（应为 0）: {diag['argmax_flips']}")
    print(f"  熵恢复误差 MAE: {diag['entropy_restore_mae']:.6f}")
    print("\n完成。")


if __name__ == "__main__":
    main()
