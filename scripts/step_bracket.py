"""Offline control: infer whether to trust a longer update from class agreement."""
from pathlib import Path
import numpy as np
from zaec_posthoc_sim import load, metrics


def read(ds, method):
    root = Path(__file__).resolve().parents[1]/"log"
    paths = list(root.glob(f"arc_v3_multi_{ds}_seed0_gpu*/post/{method}_rep1.jsonl"))
    assert len(paths) == 1
    return load(paths[0])


def main():
    print("# 步长一致性：三数据集离线对照\n")
    print("seed 0，全量配对后验各一次。两步长为 0.005 和 0.00835。两者 top-1 一致时使用等权平均后验，否则改用短步与零样本等权平均。此规则保留三个预测，不能视作单次前向。标签只进入评测。\n")
    print("|数据集|规则|Acc|ECE|NLL|Brier|相对短步纠正 / 损坏|\n|---|---|---:|---:|---:|---:|---:|")
    for ds, n in [("Flower102",2463),("DTD",1692),("Pets",3669)]:
        z, y = read(ds,"zeroshot")
        a, y1 = read(ds,"otpt_baseline")
        b, y2 = read(ds,"otpt_lr8.35")
        assert len(y)==n and np.array_equal(y,y1) and np.array_equal(y,y2)
        agree = (a.argmax(1)==b.argmax(1))[:,None]
        for name,p in [("短步",a),("长步",b),("短步与零样本均值",(a+z)/2),
                       ("双步长均值",(a+b)/2),("按一致性选择",np.where(agree,(a+b)/2,(a+z)/2))]:
            m=metrics(p,y)
            c=a.argmax(1)==y
            q=p.argmax(1)==y
            print(f"|{ds}|{name}|{m[0]:.2f}|{m[1]:.2f}|{m[2]:.3f}|{m[3]:.3f}|{(~c&q).sum()} / {(c&~q).sum()}|")


if __name__ == "__main__":
    main()
