#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paired comparison of two full-posterior dumps (pure CPU).

Used for the optimizer-state confound: "v3 with beta=0" should be identical to
O-TPT at 1.67x lr (AdamW momentum carries a 0.67*lr step when the phase-2
gradient is zero), so the two dumps must agree sample by sample, not only in
aggregate Acc/ECE.

Usage:  python scripts/compare_posteriors.py A.jsonl B.jsonl
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zaec_posthoc_sim import load, metrics  # noqa: E402

EPS = 1e-12


def main(a_path, b_path):
    pa, ya = load(a_path)
    pb, yb = load(b_path)
    assert len(ya) == len(yb) and (ya == yb).all(), "two dumps must share the same samples and labels"
    ma, ea, na, ba = metrics(pa, ya)
    mb, eb, nb, bb = metrics(pb, yb)
    d = np.abs(pa - pb)
    kl = (pa * (np.log(pa + EPS) - np.log(pb + EPS))).sum(axis=1)
    kl_rev = (pb * (np.log(pb + EPS) - np.log(pa + EPS))).sum(axis=1)
    same = pa.argmax(axis=1) == pb.argmax(axis=1)
    ca = pa.argmax(axis=1) == ya
    cb = pb.argmax(axis=1) == yb
    print(f"A = {a_path}\nB = {b_path}")
    print(f"A: Acc {ma:.2f}  ECE {ea:.2f}  NLL {na:.3f}  Brier {ba:.3f}")
    print(f"B: Acc {mb:.2f}  ECE {eb:.2f}  NLL {nb:.3f}  Brier {bb:.3f}")
    print(f"argmax agreement {100 * same.mean():.2f}%   A-only correct {int((ca & ~cb).sum())}   "
          f"B-only correct {int((cb & ~ca).sum())}")
    print(f"|pA-pB| mean {d.mean():.4f}  max {d.max():.4f}   "
          f"KL(A||B) mean {kl.mean():.4f}  KL(B||A) mean {kl_rev.mean():.4f}")
    print(f"max-prob A {pa.max(axis=1).mean():.4f}  B {pb.max(axis=1).mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
