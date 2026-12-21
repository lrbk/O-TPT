#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""跨数据集逐样本后验分析（纯 CPU）：premise 检查、事后校准头对头、翻转统计、简单混合基线。

输入各数据集 RUN_ROOT/post/ 下的 *_rep1.jsonl 后验 dump
（由 run_arc_v3_multidata.sh DUMP_POST=1 产出，同一数据集内各 dump 同序同 label）。
目录下有哪些 tag 就分析哪些 tag，其余（ZAEC / SaLS / 简单混合）只在
zeroshot / otpt_baseline 两个 tag 都存在时给出。

用法：python scripts/analyze_multi_posthoc.py [> log/arc_v3_multi_posthoc.txt]
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from zaec_posthoc_sim import load, metrics, sals, softmax_np, zaec  # noqa: E402

EPS = 1e-12
RUNS = {
    "Flower102": ROOT / "log" / "arc_v3_multi_Flower102_seed0_gpu1" / "post",
    "DTD": ROOT / "log" / "arc_v3_multi_DTD_seed0_gpu0" / "post",
    "Pets": ROOT / "log" / "arc_v3_multi_Pets_seed0_gpu1" / "post",
}
ORDER = ["zeroshot", "otpt_baseline", "otpt_2step", "v3_b0", "v3_b0.02", "v3_b0.05",
         "v3_b0.1", "v3_b0.25", "v3_b0.5", "floor_b0.1", "viewgate_b0.1",
         "reset_lr0.5", "reset_lr1", "reset_lr2.5", "reset_lr5", "emclean"]


def over_under(p, y):
    """ECE-20 的过自信/欠自信分量（百分比）。"""
    pred, conf = p.argmax(1), p.max(1)
    correct = pred == y
    bd = np.linspace(0, 1, 21)
    over = under = 0.0
    for m in range(20):
        lo, hi = bd[m], bd[m + 1]
        mask = (conf >= lo) & (conf <= hi) if m == 0 else (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        gap = conf[mask].mean() - correct[mask].mean()
        w = mask.sum() / len(y)
        over += max(gap, 0) * w
        under += max(-gap, 0) * w
    return 100 * over, 100 * under


def row(name, p, y):
    acc, ece, nll, brier = metrics(p, y)
    over, under = over_under(p, y)
    print(f"  {name:<26} Acc={acc:6.2f}  ECE={ece:5.2f}  NLL={nll:6.3f}  Brier={brier:6.3f}"
          f"  过自信={over:5.2f} 欠自信={under:5.2f}  平均置信={p.max(1).mean()*100:5.2f}")
    return acc, ece


def flips(a, b, y, tag_a, tag_b):
    """argmax 从 a 到 b 的翻转统计；并按 a 相对 y 的对错拆分。"""
    fa, fb = a.argmax(1), b.argmax(1)
    ch = fa != fb
    wc = ch & (fa != y) & (fb == y)
    cw = ch & (fa == y) & (fb != y)
    ww = ch & (fa != y) & (fb != y)
    print(f"  {tag_a} -> {tag_b}: 翻转 {ch.sum()} = 错转对 {wc.sum()} / 对转错 {cw.sum()} / 错转错 {ww.sum()}"
          f"  (净 Acc 变化 {100*((fb==y).mean()-(fa==y).mean()):+.2f})")


def mixing(p_ad, p_zs, y):
    """训练无关的简单基线：后验线性混合 / logit 插值。"""
    z_ad, z_zs = np.log(np.clip(p_ad, EPS, 1)), np.log(np.clip(p_zs, EPS, 1))
    print("  简单混合基线（无需任何梯度步）: alpha=零样本权重")
    best = {}
    for alpha in np.arange(0.1, 1.0, 0.1):
        for kind, p in (("后验混合", (1 - alpha) * p_ad + alpha * p_zs),
                        ("logit插值", softmax_np((1 - alpha) * z_ad + alpha * z_zs))):
            acc, ece, _, _ = metrics(p, y)
            key = (kind, "best_acc")
            if key not in best or acc > best[key][1]:
                best[key] = (alpha, acc, ece)
            key = (kind, "min_ece")
            if key not in best or ece < best[key][2]:
                best[key] = (alpha, acc, ece)
    for (kind, goal), (alpha, acc, ece) in sorted(best.items()):
        print(f"    {kind} {goal:<9} alpha={alpha:.1f}  Acc={acc:6.2f}  ECE={ece:5.2f}")


def main():
    for name, d in RUNS.items():
        files = {os.path.basename(f)[:-len("_rep1.jsonl")]: f
                 for f in glob.glob(str(d / "*_rep1.jsonl"))}
        if not files:
            continue
        tags = [t for t in ORDER if t in files] + sorted(t for t in files if t not in ORDER)
        post = {t: load(files[t]) for t in tags}
        # a dump still being written has fewer rows; drop it instead of failing
        n_full = max(len(v[1]) for v in post.values())
        for t in list(post):
            if len(post[t][1]) != n_full:
                print(f"  [跳过] {t}: 行数 {len(post[t][1])} != {n_full}（dump 未写完）")
                del post[t]
                tags.remove(t)
        y0 = post[tags[0]][1]
        for t in tags:
            assert (post[t][1] == y0).all(), f"{name}: dump {t} 与 {tags[0]} 顺序不一致"
        print("=" * 112)
        print(f"{name}  N={len(y0)}  K={post[tags[0]][0].shape[1]}   (rep1 后验 dump)")
        print("=" * 112)
        for t in tags:
            row(t, post[t][0], y0)
        if "zeroshot" in post and "otpt_baseline" in post:
            p_zs, p_ad = post["zeroshot"][0], post["otpt_baseline"][0]
            p_zaec, dg = zaec(p_zs, p_ad)
            row("O-TPT + ZAEC(事后)", p_zaec, y0)
            row("O-TPT + SaLS(事后)", sals(p_zs, p_ad), y0)
            print(f"  [ZAEC 诊断] 被调整样本占比 {100*dg['adjusted_frac']:.1f}%  T中位数 {dg['T_median']:.2f}"
                  f"  argmax翻转 {dg['argmax_flips']}")
        print("  【翻转统计】")
        if "zeroshot" in post:
            for t in tags:
                if t != "zeroshot":
                    flips(post["zeroshot"][0], post[t][0], y0, "zs", t)
        if "otpt_baseline" in post:
            for t in tags:
                if t not in ("zeroshot", "otpt_baseline"):
                    flips(post["otpt_baseline"][0], post[t][0], y0, "O-TPT", t)
        if "zeroshot" in post and "otpt_baseline" in post:
            mixing(post["otpt_baseline"][0], post["zeroshot"][0], y0)
        print()


if __name__ == "__main__":
    main()
