"""Score all rivals on exactly the same images. No label enters predict()."""
import json
import sys
from pathlib import Path
import numpy as np
from zaec_posthoc_sim import metrics

SIZES = {"Flower102": (2463, 102), "DTD": (1692, 47), "Pets": (3669, 37)}


def predict(a, z, v, neighbor):
    rows = np.arange(len(a))
    order = np.argsort(-a, axis=1, kind="stable")
    first = order[:, 0]
    yield "clean", a
    yield "clean_zs_mix", (a + z) / 2
    yield "all_view_mix", (a + v) / 2
    for tag, rival in [("runner_up", order[:, 1]), ("text_neighbor", neighbor)]:
        cols = np.column_stack((first, rival))
        av, vv = a[rows[:, None], cols], v[rows[:, None], cols]
        mass = av.sum(1, keepdims=True)
        den = vv.sum(1, keepdims=True)
        conditional = np.divide(vv, den, out=(av / mass).copy(), where=den > 0)
        p = a.copy()
        p[rows[:, None], cols] = (av + mass * conditional) / 2
        yield tag, p
    # Fallback family: preserve the adapted probability spectrum while letting
    # pooled views rank classes, or intervene only on clean/augmented disagreement.
    pooled = (a + v) / 2
    ranked = np.argsort(-pooled, axis=1, kind="stable")
    p = np.empty_like(a)
    p[rows[:, None], ranked] = np.take_along_axis(a, order, axis=1)
    yield "view_rank_only", p
    yield "disagreement_mix", np.where((v.argmax(1) != first)[:, None], pooled, a)


def score(path, ds, size):
    records = [json.loads(line) for line in Path(path).open()]
    n, k = SIZES[ds]
    if size != "full":
        n = int(size)
    assert len(records) == n and [r["i"] for r in records] == list(range(n))
    y, neighbor = [np.array([r[key] for r in records]) for key in ("y", "neighbor")]
    data = []
    for key in ("a", "z", "v"):
        x = np.array([r[key] for r in records])
        assert x.shape == (n, k) and np.isfinite(x).all() and x.min() >= 0
        assert np.allclose(x.sum(1), 1, atol=.002)
        data.append(x / x.sum(1, keepdims=True))
    initial = data[0].argmax(1)
    assert ((neighbor >= 0) & (neighbor < k) & (neighbor != initial)).all()
    result = {}
    for name, p in predict(*data, neighbor):
        assert np.allclose(p.sum(1), 1) and p.min() >= 0
        pred = p.argmax(1)
        result[name] = dict(zip(("Acc", "ECE", "NLL", "Brier"), metrics(p, y)))
        result[name].update(n=n, recovered=int(((initial != y) & (pred == y)).sum()),
                            harmed=int(((initial == y) & (pred != y)).sum()))
    return result


def cell(root, ds, seed, base):
    return json.loads((root / f"{ds}_{seed}_{base}.json").read_text())


def decide(root):
    for stage, rules in enumerate((("runner_up", "text_neighbor", "all_view_mix", "clean_zs_mix", "clean"),
                                   ("view_rank_only", "disagreement_mix")), 1):
        candidates = []
        for base, name in ((b,r) for b in ("otpt","atpt") for r in rules):
            d = []
            for ds in SIZES:
                a = cell(root, ds, 0, base)[name]
                b = cell(root, ds, 0, "otpt")["clean"]
                d.append([a[key] - b[key] for key in ("Acc", "ECE", "NLL", "Brier")])
            d = np.array(d)
            if d[:, 0].min() >= -.3 and d[:, 1].max() <= .3 and d[:, 1].mean() <= -.3 and max(d[:, 2:].mean(0)) <= 0:
                candidates.append((d[:, 1].mean(), -d[:, 0].mean(), base, name))
        if candidates:
            _, _, base, name = min(candidates)
            return dict(base=base, rule=name, passed=len(candidates), stage=stage)
    return dict(base="stop", rule="none", passed=0, stage=2)


def report(root):
    decision = decide(root)
    print("# 三数据集：角度近邻与增强视图校正\n")
    print("筛选决定：`%s / %s`；达到预设门槛的组合 %d 个。seed 0 为探索性筛选，同一批图像上的换种子只检验重复性。\n" %
          (decision["base"], decision["rule"], decision["passed"]))
    print("|数据集|seed|主干方法|读出规则|Acc|ECE|NLL|Brier|纠正 / 损坏（对同方法 clean）|\n|---|---:|---|---|---:|---:|---:|---:|---:|")
    for ds in SIZES:
        for seed in (0, 1, 2):
            for base in ("otpt", "atpt"):
                if not (root / f"{ds}_{seed}_{base}.json").exists():
                    continue
                for rule, r in cell(root, ds, seed, base).items():
                    print(f"|{ds}|{seed}|{base}|{rule}|{r['Acc']:.2f}|{r['ECE']:.2f}|{r['NLL']:.3f}|{r['Brier']:.3f}|{r['recovered']} / {r['harmed']}|")


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    if op == "report":
        report(Path(args[0]))
    elif op == "decide":
        print(json.dumps(decide(Path(args[0]))))
    elif op == "score":
        print(json.dumps(score(*args), indent=2, allow_nan=False))
