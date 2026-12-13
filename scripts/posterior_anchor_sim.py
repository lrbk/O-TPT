#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全后验锚定模拟（v3 机制忠实验证，无需 GPU）。

输入两份带 'post' 字段的 JSONL（zero-shot / adapted，同序同 label）。
在完整 102 维后验上评估候选机制的 Acc / ECE(20) / NLL / Brier：
  M0 纯 adapted、纯 zero-shot 参照；
  M1 硬门控凸混合  p=(1-g)p_ad+g p_zs, g=1[u_zs<=tau]；
  M2 sigmoid 平滑门控 g=sigmoid((tau-u)/Ts)；
  M3 无参数门控 g=1-u_zs 与 g=H(p_zs)/log K；
  M4 argmax 保护混合（混合后 argmax 若偏离 adapted 则回退 adapted，Acc 严格不降于 adapted）；
  M5 KL(p_ad||p_zs) 诊断：按 correct 分组、与不确定信号的相关。

用法：python scripts/posterior_anchor_sim.py [zs.jsonl] [ad.jsonl]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
ZS_PATH = ROOT / "log" / "cal_post" / "zeroshot.jsonl"
AD_PATH = ROOT / "log" / "cal_post" / "adapted.jsonl"
NUM_BINS = 20
EPS = 1e-12


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    assert "post" in rows[0], f"{path} 缺少 post 字段（需 ARC_POST_DEBUG=1 重跑）"
    p = np.array([r["post"] for r in rows], dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    label = np.array([r["label"] for r in rows], dtype=np.int64)
    return p, label


def metrics(p, label):
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    correct = (pred == label).astype(np.int64)
    acc = 100 * correct.mean()
    # ECE 20-bin, 与 ECE_Loss 同口径（lower < conf <= upper）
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
    tail = "" if base is None else f"  ΔECE={ece - base[1]:+.3f} ΔNLL={nll - base[2]:+.4f} ΔBrier={brier - base[3]:+.4f}"
    print(f"{name:<34} Acc={acc:6.2f}  ECE={ece:5.3f}  NLL={nll:6.4f}  Brier={brier:6.4f}{tail}")
    return acc, ece, nll, brier


def main():
    zs_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ZS_PATH
    ad_path = Path(sys.argv[2]) if len(sys.argv) > 2 else AD_PATH
    p_zs, label = load(zs_path)
    p_ad, label2 = load(ad_path)
    assert len(label) == len(label2) and (label == label2).all(), "配对顺序不一致"
    n, K = p_ad.shape
    u = p_zs.max(axis=1)  # zero-shot 置信度作为在线门控信号（适应前即可免费获得）

    print("=" * 110)
    print(f"全后验锚定模拟 N={n} K={K}（门控信号 u=zero-shot 置信度）")
    print("=" * 110)
    base = show("M0a pure adapted", p_ad, label)
    show("M0b pure zero-shot", p_zs, label, base)

    print("\n【M1】硬门控凸混合 g=1[u<=tau]")
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        g = (u <= tau).astype(float)[:, None]
        p_mix = (1 - g) * p_ad + g * p_zs
        show(f"hard tau={tau:.2f} (gate {100 * g.mean():.1f}%)", p_mix, label, base)

    print("\n【M2】sigmoid 平滑门控 g=sigmoid((tau-u)/Ts)")
    for tau in [0.4, 0.5, 0.6, 0.7]:
        for Ts in [0.02, 0.05, 0.10]:
            g = 1.0 / (1.0 + np.exp((u - tau) / Ts))
            p_mix = (1 - g[:, None]) * p_ad + g[:, None] * p_zs
            show(f"smooth tau={tau:.2f} Ts={Ts:.2f}", p_mix, label, base)

    print("\n【M3】无参数门控")
    g_lin = np.clip(1 - u, 0, 1)
    p_mix = (1 - g_lin[:, None]) * p_ad + g_lin[:, None] * p_zs
    show("g=1-u_zs", p_mix, label, base)
    ent = -(p_zs * np.log(np.clip(p_zs, EPS, 1.0))).sum(axis=1) / math.log(K)
    p_mix = (1 - ent[:, None]) * p_ad + ent[:, None] * p_zs
    show("g=H(p_zs)/logK", p_mix, label, base)

    print("\n【M4】argmax 保护混合（混合后若 argmax≠adapted argmax，整条回退 adapted）")
    pred_ad = p_ad.argmax(axis=1)
    for tau in [0.5, 0.6, 0.7, 0.8]:
        g = (u <= tau).astype(float)[:, None]
        p_mix = (1 - g) * p_ad + g * p_zs
        flip = p_mix.argmax(axis=1) != pred_ad
        p_prot = p_mix.copy()
        p_prot[flip] = p_ad[flip]
        show(f"protected hard tau={tau:.2f} flip={flip.sum()}", p_prot, label, base)
    g_lin = np.clip(1 - u, 0, 1)
    p_mix = (1 - g_lin[:, None]) * p_ad + g_lin[:, None] * p_zs
    flip = p_mix.argmax(axis=1) != pred_ad
    p_prot = p_mix.copy()
    p_prot[flip] = p_ad[flip]
    show(f"protected g=1-u flip={flip.sum()}", p_prot, label, base)

    print("\n【M5】KL(p_ad||p_zs) 诊断（KL 锚定损失的前提：不确定样本漂移是否更大）")
    kl = (p_ad * (np.log(np.clip(p_ad, EPS, 1.0)) - np.log(np.clip(p_zs, EPS, 1.0)))).sum(axis=1)
    correct_ad = (pred_ad == label)
    print(f"  KL 总体 mean={kl.mean():.5f} median={np.median(kl):.5f}")
    print(f"  KL adapted-correct mean={kl[correct_ad].mean():.5f}  adapted-wrong mean={kl[~correct_ad].mean():.5f}")
    print(f"  KL vs u_zs Pearson={stats.pearsonr(kl, u)[0]:.4f} Spearman={stats.spearmanr(kl, u)[0]:.4f}")
    print(f"  KL vs entropy(zs) Pearson={stats.pearsonr(kl, ent * math.log(K))[0]:.4f}")
    print("\n完成。")


if __name__ == "__main__":
    main()
