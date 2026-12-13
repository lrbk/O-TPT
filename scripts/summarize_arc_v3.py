#!/usr/bin/env python
"""Aggregate ARC-TPT v3 full-run repeated CSVs into a noise-aware summary.

Scans one or more run directories (e.g. the two per-GPU roots produced by
run_arc_v3_full.sh) for ``full/<tag>_rep<N>.csv``, groups rows by tag, and
reports mean +/- std for Accuracy / Top-5 / ECE, the delta versus the
same-batch O-TPT baseline, and a credibility flag against the project rule
that ECE differences below 0.3 are inside the CUDA noise band.

Usage:
  python scripts/summarize_arc_v3.py log/arc_v3_full_Flower102_seed0_gpu0 \
                                     log/arc_v3_full_Flower102_seed0_gpu1
"""
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

METRICS = [("Accuracy", "Acc"), ("Top-5 acc.", "Top5"), ("ECE.", "ECE")]
NOISE_ECE = 0.30   # project credibility threshold (CUDA sigma ~0.06, diffs < 0.3 untrusted)
NOISE_ACC = 0.30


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


def main(roots):
    records = defaultdict(list)          # tag -> list of metric dicts
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "full", "*_rep*.csv"))):
            name = os.path.basename(path)
            tag = re.sub(r"_rep\d+\.csv$", "", name)
            metrics = read_csv(path)
            if metrics:
                records[tag].append((name, metrics))

    if not records:
        print("no repeat CSVs found under: %s" % " ".join(roots))
        return 1

    summary = {}
    for tag, rows in records.items():
        agg = {}
        for key, short in METRICS:
            vals = np.array([m[key] for _, m in rows if key in m])
            agg[short] = (vals.mean(), vals.std(ddof=0), len(vals))
        summary[tag] = agg

    base = summary.get("otpt_baseline")
    print("%-16s %5s | %-18s %-18s %-18s" % ("tag", "n", "Acc", "Top5", "ECE"))
    print("-" * 86)
    order = ["otpt_baseline"] + sorted(t for t in summary if t != "otpt_baseline")
    for tag in order:
        agg = summary[tag]
        n = agg["Acc"][2]
        cells = []
        for short in ("Acc", "Top5", "ECE"):
            mu, sd, _ = agg[short]
            cells.append("%6.2f +/- %5.2f" % (mu, sd))
        print("%-16s %5d | %-18s %-18s %-18s" % (tag, n, *cells))

    if base is not None:
        print("\ndelta vs otpt_baseline (positive ECE delta = worse calibration):")
        print("%-16s %-14s %-14s %s" % ("tag", "dAcc", "dECE", "verdict"))
        print("-" * 70)
        b_acc, b_ece = base["Acc"][0], base["ECE"][0]
        for tag in order:
            if tag == "otpt_baseline":
                continue
            agg = summary[tag]
            d_acc = agg["Acc"][0] - b_acc
            d_ece = agg["ECE"][0] - b_ece
            flags = []
            if abs(d_ece) < NOISE_ECE:
                flags.append("ECE diff inside noise band (<0.3)")
            else:
                flags.append("ECE significantly %s" % ("lower" if d_ece < 0 else "higher"))
            if d_acc < -NOISE_ACC:
                flags.append("Acc loss exceeds noise band")
            elif d_acc > NOISE_ACC:
                flags.append("Acc gain exceeds noise band")
            print("%-16s %+6.2f        %+6.2f        %s" % (tag, d_acc, d_ece, "; ".join(flags)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["."]))
