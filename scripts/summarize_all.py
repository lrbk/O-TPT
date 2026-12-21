#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the paper tables from every ARC-TPT run root (pure CPU).

Per dataset: mean +/- std of Accuracy / Top-5 / ECE over the repeat CSVs found
under <root>/full/<tag>_rep<N>.csv, delta versus the same-dataset O-TPT
baseline with the 0.3 noise-band verdict, and NLL / Brier from the rep1
posterior dumps under <root>/post/<tag>_rep1.jsonl when they exist.

Usage:  python scripts/summarize_all.py            # plain tables
        python scripts/summarize_all.py --md       # markdown tables for the paper
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "log")
METRICS = [("Accuracy", "Acc"), ("Top-5 acc.", "Top5"), ("ECE.", "ECE")]
NOISE = 0.30

DATASETS = {
    "Flower102": [LOG + "/arc_v3_full_Flower102_seed0_gpu0", LOG + "/arc_v3_full_Flower102_seed0_gpu1"],
    "DTD": [LOG + "/arc_v3_multi_DTD_seed0_gpu0"],
    "Pets": [LOG + "/arc_v3_multi_Pets_seed0_gpu1"],
}
DUMPS = {
    "Flower102": LOG + "/arc_v3_multi_Flower102_seed0_gpu1/post",
    "DTD": LOG + "/arc_v3_multi_DTD_seed0_gpu0/post",
    "Pets": LOG + "/arc_v3_multi_Pets_seed0_gpu1/post",
}
ORDER = ["zeroshot", "otpt_baseline", "otpt_2step", "otpt_lr8.35", "otpt_lr10", "v3_b0",
         "v3_b0.02", "v3_b0.05", "v3_b0.1", "v3_b0.25", "v3_b0.5", "v3_b1",
         "reset_lr0.5", "reset_lr1", "reset_lr2.5", "reset_lr5",
         "floor_b0.1", "viewgate_b0.1", "emclean"]


def read_csv(path):
    out = {}
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0] in dict(METRICS):
                try:
                    out[row[0]] = float(row[1].strip())
                except ValueError:
                    pass
    return out


def nll_brier(path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from zaec_posthoc_sim import load, metrics
    p, y = load(path)
    _, _, nll, brier = metrics(p, y)
    return nll, brier, len(y)


def collect(roots):
    rec = defaultdict(list)
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "full", "*_rep*.csv"))):
            tag = re.sub(r"_rep\d+\.csv$", "", os.path.basename(path))
            m = read_csv(path)
            if len(m) == len(METRICS):
                rec[tag].append(m)
    return rec


def verdict(d_acc, d_ece):
    f = []
    f.append("ECE 持平" if abs(d_ece) < NOISE else ("ECE 降" if d_ece < 0 else "ECE 升"))
    f.append("Acc 持平" if abs(d_acc) < NOISE else ("Acc 升" if d_acc > 0 else "Acc 降"))
    return "，".join(f)


def main(md=False):
    for ds, roots in DATASETS.items():
        rec = collect(roots)
        if not rec:
            continue
        tags = [t for t in ORDER if t in rec] + sorted(t for t in rec if t not in ORDER)
        base = rec.get("otpt_baseline")
        b_acc = np.mean([m["Accuracy"] for m in base]) if base else None
        b_ece = np.mean([m["ECE."] for m in base]) if base else None
        print("\n#### %s" % ds)
        if md:
            print("| 配置 | n | Acc ↑ | ECE ↓ | Top-5 | ΔAcc | ΔECE | NLL ↓ | Brier ↓ |")
            print("|---|---|---|---|---|---|---|---|---|")
        for t in tags:
            rows = rec[t]
            acc = np.array([m["Accuracy"] for m in rows])
            ece = np.array([m["ECE."] for m in rows])
            top5 = np.array([m["Top-5 acc."] for m in rows])
            nb = ""
            dp = os.path.join(DUMPS.get(ds, ""), t + "_rep1.jsonl")
            if os.path.isfile(dp):
                try:
                    nll, brier, n = nll_brier(dp)
                    nb = "%.3f / %.3f" % (nll, brier)
                except Exception:
                    nb = ""
            d_acc = acc.mean() - b_acc if b_acc is not None else float("nan")
            d_ece = ece.mean() - b_ece if b_ece is not None else float("nan")
            if md:
                print("| %s | %d | %.2f ± %.2f | %.2f ± %.2f | %.2f | %+.2f | %+.2f | %s |" % (
                    t, len(rows), acc.mean(), acc.std(), ece.mean(), ece.std(), top5.mean(),
                    d_acc, d_ece, nb or "—"))
            else:
                print("%-16s n=%d  Acc %6.2f±%4.2f  ECE %5.2f±%4.2f  Top5 %5.2f  "
                      "dAcc %+5.2f  dECE %+5.2f  NLL/Brier %-14s [%s]" % (
                          t, len(rows), acc.mean(), acc.std(), ece.mean(), ece.std(), top5.mean(),
                          d_acc, d_ece, nb or "-", verdict(d_acc, d_ece)))
    return 0


if __name__ == "__main__":
    sys.exit(main("--md" in sys.argv[1:]))
